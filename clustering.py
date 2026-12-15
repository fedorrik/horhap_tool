#!/usr/bin/env python3
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys
from pathlib import Path

from Bio.SeqIO import parse
from collections import Counter
from datetime import datetime
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import dendrogram, fcluster
from tqdm import tqdm


# ------------------------------------------------------------
# IO / parsing
# ------------------------------------------------------------
# Required fasta header format: stv::chr:start-end
# Example: S2C8H1L.1-11::chr8:44244904-44246772
def read_alignment_fasta(alignment_file):
    mfa = [[record.id, str(record.seq).upper()] for record in parse(alignment_file, "fasta")]
    if not mfa:
        raise ValueError(f"Empty FASTA: {alignment_file}")

    if "::" not in mfa[0][0]:
        mfa = [["stv::" + i[0], i[1]] for i in mfa]

    # remove (+) and (-) from names
    for i in mfa:
        i[0] = i[0].replace("(+)", "").replace("(-)", "")

    mfa = sorted(mfa, key=lambda x: (x[0].split("::")[1].split(":")[0], int(x[0].split("-")[-1])))
    return mfa


# ------------------------------------------------------------
# Core helpers
# ------------------------------------------------------------
def get_consensus(mfa):
    consensus_seq = ""
    len_seq = len(mfa[0][1])
    for nucl_index in range(len_seq):
        cnt = Counter([seq[nucl_index] for _, seq in mfa])
        consensus_nucleotide = cnt.most_common(1)[0][0]
        if consensus_nucleotide == "-" and len(cnt) == 1:
            continue
        if consensus_nucleotide == "-":
            consensus_nucleotide = cnt.most_common(2)[1][0]
        consensus_seq += consensus_nucleotide
    return consensus_seq



def get_export_consensus(mfa):
    """Build FASTA consensus, omitting columns whose most common symbol is a gap.

    Ties follow Counter.most_common: the first encountered symbol wins.
    """
    consensus_seq = []
    for nucl_index in range(len(mfa[0][1])):
        cnt = Counter(seq[nucl_index] for _, seq in mfa)
        consensus_nucleotide = cnt.most_common(1)[0][0]
        if consensus_nucleotide != "-":
            consensus_seq.append(consensus_nucleotide)
    return "".join(consensus_seq)


def find_dash_ranges(s):
    positions = np.where(np.array(list(s)) == "-")[0]
    if len(positions) == 0:
        return []
    breaks = np.diff(positions) > 1
    range_starts = np.insert(positions[1:][breaks], 0, positions[0])
    range_ends = np.append(positions[:-1][breaks], positions[-1])
    return list(zip(range_starts, range_ends))


def localization_score(clusters):
    n_clust = len(set(clusters))
    good_contacts = n_clust - 1
    i_prev = None
    for i in clusters:
        if i == i_prev:
            good_contacts += 1
        i_prev = i
    return round(good_contacts / len(clusters), 4)


def horhap_size_ratios(clusters):
    horhaps_cnt = [i[1] for i in Counter(clusters).most_common()]
    ratios = [round(i / len(clusters), 3) for i in horhaps_cnt]
    return ratios


def fcluster_horhaps(linkage_matrix, n_clust):
    """
    Return flat clusters targeting n_clust groups.

    Using criterion="distance" with an epsilon below a merge height can overshoot when
    several merges share the same height. criterion="maxclust" is stable for this use
    and avoids accidental C19/C20 labels when k=18 was requested.
    """
    clusters = fcluster(linkage_matrix, t=n_clust, criterion="maxclust")
    return clusters


def prepare_output_paths(output_prefix):
    output_prefix = Path(output_prefix)
    parent_dir = output_prefix.parent if str(output_prefix.parent) != '' else Path('.')
    base_name = output_prefix.name

    out_dirs = {
        "beds": parent_dir / "horhap_beds",
        "pngs": parent_dir / "pngs",
        "fastas": parent_dir / "fastas",
        "cons": parent_dir / "cons_fa",
        "divergence": parent_dir / "divergence_tsvs",
    }

    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    return base_name, out_dirs


def get_hohrhap_divergence_from_pdist(names_subset, name_to_idx, y, verbose):
    """
    Compute mean pairwise distance within a horhap using the GLOBAL pdist condensed vector y.
    """
    m = len(names_subset)
    if m <= 1:
        return 0.0

    idxs = sorted(name_to_idx[n] for n in names_subset)
    n = len(name_to_idx)

    def cidx(i, j):
        return n * i - (i * (i + 1)) // 2 + (j - i - 1)

    vals = []
    for a in range(m - 1):
        i = idxs[a]
        for b in range(a + 1, m):
            j = idxs[b]
            vals.append(y[cidx(i, j)])

    return float(np.mean(vals)) if vals else 0.0


# ------------------------------------------------------------
# Cluster naming / colors
# ------------------------------------------------------------
def get_palette_for_k(n_clust):
    cmap = plt.get_cmap("tab10") if n_clust <= 10 else plt.get_cmap("tab20")
    return [cmap(i) for i in range(n_clust)]


def get_cluster_id_to_color_for_k(n_clust):
    palette = get_palette_for_k(n_clust)
    return {f"C{i + 1}": palette[i] for i in range(n_clust)}


def get_sequence_group_from_name(name):
    """
    Extract sequence group from the name before coordinates.

    Example:
    HG02055.mat.cen12_1:27879084-27880441 -> 1
    """
    seq_name = name.split("::", 1)[1] if "::" in name else name
    seq_prefix = seq_name.split(":", 1)[0]

    if "_" in seq_prefix:
        return seq_prefix.rsplit("_", 1)[1]
    if "-" in seq_prefix:
        return seq_prefix.rsplit("-", 1)[1]
    return "NA"


def parse_hor_name_interval(name):
    stv, rest = name.split("::", 1)
    chrom, coords = rest.split(":", 1)
    start, end = coords.split("-", 1)
    return stv, chrom, int(start), int(end)


def coord_sort_key(name):
    _, chrom, start, end = parse_hor_name_interval(name)
    return chrom, start, end, name


def sort_group_labels(group_labels):
    def sort_key(group_label):
        return (0, int(group_label)) if group_label.isdigit() else (1, group_label)

    return sorted(group_labels, key=sort_key)


def get_sequence_group_to_color(hor_names):
    group_labels = sort_group_labels({get_sequence_group_from_name(name) for name in hor_names})
    cmap = plt.get_cmap("tab10") if len(group_labels) <= 10 else plt.get_cmap("tab20")
    return {group_label: cmap(i % cmap.N) for i, group_label in enumerate(group_labels)}


def read_sequence_group_colors(color_file):
    group_to_color = {}

    with open(color_file) as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f"Bad color line {line_number} in {color_file}: expected group<TAB>r,g,b")

            group = fields[0]
            rgb_fields = fields[1].split(",")
            if len(rgb_fields) != 3:
                raise ValueError(f"Bad RGB on line {line_number} in {color_file}: expected r,g,b")

            try:
                rgb = tuple(int(value) for value in rgb_fields)
            except ValueError as exc:
                raise ValueError(f"Bad RGB on line {line_number} in {color_file}: expected integers") from exc

            if any(value < 0 or value > 255 for value in rgb):
                raise ValueError(f"Bad RGB on line {line_number} in {color_file}: values must be 0..255")

            group_to_color[group] = tuple(value / 255 for value in rgb)

    if not group_to_color:
        raise ValueError(f"Empty color file: {color_file}")

    return group_to_color


def get_sequence_group_to_color_from_file_or_palette(hor_names, color_file=None):
    if color_file is None:
        return None

    group_to_color = read_sequence_group_colors(color_file)
    missing_groups = sort_group_labels(
        {get_sequence_group_from_name(name) for name in hor_names if get_sequence_group_from_name(name) not in group_to_color}
    )
    if missing_groups:
        raise ValueError(f"Missing colors for sequence groups in {color_file}: {', '.join(missing_groups)}")

    return group_to_color


def fcluster_labels_to_cluster_ids(clusters):
    """
    Map raw fcluster labels to C1..Ck preserving raw fcluster label order:
    smallest raw label -> C1, next raw label -> C2, ...
    """
    uniq = sorted(set(clusters))
    raw_to_cluster_id = {raw_label: f"C{i + 1}" for i, raw_label in enumerate(uniq)}
    cluster_ids = [raw_to_cluster_id[x] for x in clusters]
    return cluster_ids, raw_to_cluster_id


def build_link_color_func(linkage_matrix, leaf_cluster_ids, cluster_id_to_color):
    """
    leaf_cluster_ids must be in the original observation order used to build linkage_matrix.

    Rule:
    - leaf gets color of its cluster
    - internal node gets that same color if both children have same color
    - otherwise internal node is black
    """
    n_leaves = linkage_matrix.shape[0] + 1
    node_color = {}

    for leaf_id in range(n_leaves):
        cluster_id = leaf_cluster_ids[leaf_id]
        node_color[leaf_id] = mcolors.to_hex(cluster_id_to_color[cluster_id])

    for i, (left, right, _, _) in enumerate(linkage_matrix):
        left = int(left)
        right = int(right)
        node_id = n_leaves + i

        c1 = node_color[left]
        c2 = node_color[right]
        node_color[node_id] = c1 if c1 == c2 else "black"

    return lambda node_id: node_color[node_id]


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_maps_of_few_k(linkage_matrix, output_prefix, verbose):
    output_base, out_dirs = prepare_output_paths(output_prefix)
    ks = list(range(2, 21))
    fig, ax = plt.subplots(1, len(ks), figsize=(2 * len(ks), 10))

    if len(ks) == 1:
        ax = [ax]

    for n_clust in tqdm(ks, disable=not verbose):
        ax_id = n_clust - 2
        clusters = fcluster_horhaps(linkage_matrix, n_clust)
        cluster_ids, _ = fcluster_labels_to_cluster_ids(clusters)
        cluster_id_to_color = get_cluster_id_to_color_for_k(n_clust)
        n_seq = len(clusters)

        for i in range(n_seq):
            cluster_id = cluster_ids[i]
            color = cluster_id_to_color[cluster_id]
            y_position = n_seq - (i + 1)
            ax[ax_id].add_patch(Rectangle(xy=(0, y_position), width=1, height=1, facecolor=color))

        ax[ax_id].set_ylim([0, n_seq])
        ax[ax_id].set_xlim([0, 1])
        ax[ax_id].get_xaxis().set_visible(False)
        ax[ax_id].get_yaxis().set_visible(False)
        ax[ax_id].text(0.5, -1, f"k={n_clust}", va="top", ha="center")

    plt.savefig(out_dirs["pngs"] / f"{output_base}_choose_k.png", bbox_inches="tight", dpi=200)
    plt.close()


def set_y_tick_labels(ax, alignment_list, plot_seq_names=False):
    chroms_cnt = Counter([i[0].split("::")[1].split(":")[0] for i in alignment_list])
    chroms_sorted = sorted(chroms_cnt.keys())
    tick_label = []
    for chrom in chroms_sorted:
        chrom_hor_cnt = chroms_cnt[chrom]
        tick_label += [i for i in range(chrom_hor_cnt)]

    tick_label = np.array(tick_label[::-1])
    start_indices = np.where(tick_label == 0)[0]

    tick_number = []
    start_prev = 0
    for i in range(len(start_indices)):
        n = start_indices[i]
        while n > start_prev:
            tick_number.append(n)
            n -= 100
        start_prev = start_indices[i]

    tick_label = tick_label[tick_number]
    ax.set_yticks(tick_number)
    ax.set_yticklabels(tick_label)

    if plot_seq_names:
        for chrom, start in zip(chroms_sorted, start_indices[::-1]):
            ax.text(
                1.02, start, chrom,
                rotation=0,
                va="top",
                ha="left",
                transform=ax.get_yaxis_transform()
            )


def get_dendrogram_leaf_order(linkage_matrix):
    """
    Get stable leaf order once. Coloring changes with k, but leaf order does not.
    """
    dendr = dendrogram(
        linkage_matrix,
        truncate_mode="none",
        color_threshold=0,
        above_threshold_color="black",
        no_labels=True,
        orientation="left",
        no_plot=True,
    )
    return dendr["leaves"][::-1]


def build_mutation_image(alignment_list, hor_names_sorted, verbose, mutation_width=1, hide_gaps=None):
    """
    Render mutation/gap matrix once as an RGB image in fixed dendrogram order.
    Each mutation is widened symmetrically to mutation_width alignment columns.
    Reuse this image for all k.
    """
    # Keep original column coordinates, including columns consisting only of gaps.
    consensus = "".join(
        next((base for base, _ in Counter(column).most_common() if base != "-"), "-")
        for column in zip(*(seq for _, seq in alignment_list))
    )
    alignment_dict = {i[0]: i[1] for i in alignment_list}

    n_seq = len(hor_names_sorted)
    len_seq = len(consensus)
    img = np.ones((n_seq, len_seq, 3), dtype=np.float32)

    nucl_colors_dict_bright = {
        "A": (0, 1, 0),
        "T": (1, 0, 0),
        "G": (0.67, 0, 1),
        "C": (0, 0, 1),
        "N": (0, 0, 0),
        "-": (0.67, 0.67, 0.67),
    }

    for seq_index in tqdm(range(n_seq), disable=not verbose):
        hor_name = hor_names_sorted[seq_index]
        hor_seq = alignment_dict[hor_name]

        for nucl_index in range(len_seq):
            nucl = hor_seq[nucl_index]
            if nucl == "-":
                continue
            if nucl != consensus[nucl_index]:
                img[seq_index, nucl_index, :] = nucl_colors_dict_bright.get(nucl, (0, 0, 0))

        for start, end in find_dash_ranges(hor_seq):
            img[seq_index, start:end + 1, :] = nucl_colors_dict_bright["-"]

    if mutation_width > 1:
        radius = mutation_width // 2
        original_img = img.copy()
        if hide_gaps is not None and hide_gaps is not False:
            keep_columns, _ = get_hidden_gap_regions(alignment_list, hide_gaps)
            # Hidden columns must not leave widened gray/color pixels behind.
            original_img[:, ~keep_columns, :] = 1
        for offset in range(-radius, radius + 1):
            source_start = max(0, -offset)
            source_end = min(len_seq, len_seq - offset)
            target_start = source_start + offset
            target_end = source_end + offset
            source = original_img[:, source_start:source_end, :]
            colored = np.any(source != 1, axis=2)
            target = img[:, target_start:target_end, :]
            target[colored] = source[colored]

    return img, consensus


def gap_percentage(value):
    percent = float(value)
    if not 0 <= percent <= 100:
        raise argparse.ArgumentTypeError("gap percentage must be between 0 and 100")
    return percent


def get_hidden_gap_regions(alignment_list, hide_gaps=True):
    """Collapse runs of gapped columns matching the requested percentage cutoff."""
    # Preserve the original boolean API for callers using hide_gaps=True.
    cutoff = 0.5 if hide_gaps is True else hide_gaps / 100
    gap_counts = np.zeros(len(alignment_list[0][1]), dtype=np.int64)
    for _, seq in alignment_list:
        gap_counts += np.fromiter((base == "-" for base in seq), dtype=bool,
                                  count=len(gap_counts))
    frequencies = gap_counts / len(alignment_list)
    hidden = (gap_counts > 0) & (frequencies >= cutoff)
    boundaries = np.diff(np.r_[False, hidden, False].astype(np.int8))
    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)
    visible_before = np.r_[0, np.cumsum(~hidden)]
    markers = []
    for start, end in zip(starts, ends):
        frequency = float(frequencies[start:end].mean())
        scaled = (frequency - cutoff) / (1 - cutoff) if cutoff < 1 else 1.0
        opacity = float(0.1 + 0.9 * np.clip(scaled, 0, 1) ** 12)
        gap_length = int(end - start)
        marker_size = float(5.0 + min(4.0, np.log10(gap_length) * 2.0))
        markers.append((int(visible_before[start]), opacity, marker_size))
    return ~hidden, markers


def draw_mutation_panel(ax, mutation_img, gap_regions=None):
    if gap_regions is not None:
        keep_columns, markers = gap_regions
        mutation_img = mutation_img[:, keep_columns, :]
    else:
        markers = []
    n_seq, len_seq = mutation_img.shape[:2]
    if len_seq:
        ax.imshow(
            mutation_img,
            aspect="auto",
            interpolation="nearest",
            origin="upper",
            extent=(0, len_seq, 0, n_seq),
        )
        ax.set_xlim([0, len_seq])
    else:
        # No image or placeholder column when the entire alignment is hidden.
        ax.set_xlim([-0.5, 0.5])
        ax.set_axis_off()
    ax.set_ylim([0, n_seq])
    ax.get_yaxis().set_visible(False)
    for position, opacity, marker_size in markers:
        ax.plot(position, 1.012, marker="v", markersize=marker_size, linestyle="none",
                color="black", alpha=opacity, markeredgewidth=0,
                transform=ax.get_xaxis_transform(), clip_on=False)


def create_plot_layout(hor_names, right_panel_track=False, right_panel_admixture=False,
                       bed_tracks=None, right_panel_order=None):
    """Create optional horizontal summary rows, grouped by assembly/chromosome."""
    groups = {}
    for name in sorted(hor_names, key=coord_sort_key):
        _, chrom, start, end = parse_hor_name_interval(name)
        groups.setdefault(chrom, []).append((start, end, name))
    if right_panel_order:
        ranks = {name: index for index, name in enumerate(dict.fromkeys(right_panel_order))}
        groups = dict(sorted(groups.items(), key=lambda item: (ranks.get(item[0], len(ranks)), item[0])))
    modes = (["track"] if right_panel_track else []) + (["admixture"] if right_panel_admixture else [])
    bed_tracks = bed_tracks or []
    row_height = 0.5 + (0.15 if len(modes) == 2 else 0) + (0.18 * len(bed_tracks) if right_panel_track else 0)
    height = max(10, len(groups) * row_height) if modes else 10
    fig = plt.figure(figsize=(19.5 if modes else 15, height))
    grid = fig.add_gridspec(1, 3 if modes else 2,
                           width_ratios=[5, 25, 10] if modes else [5, 25], wspace=0.04)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    summary_axes = []
    if modes:
        rows = grid[0, 2].subgridspec(len(groups), 1, hspace=0.9)
        for row_index, (chrom, intervals) in enumerate(groups.items()):
            bars = rows[row_index, 0].subgridspec(
                len(modes), 1, hspace=0.08,
                height_ratios=[1 + len(bed_tracks) if mode == "track" else 1 for mode in modes])
            for mode_index, mode in enumerate(modes):
                ax = fig.add_subplot(bars[mode_index, 0])
                if mode_index == 0:
                    ax.set_title(chrom, fontsize=6, loc="left", pad=2)
                summary_axes.append((ax, mode, chrom, intervals))
    return fig, axes, summary_axes


def draw_horizontal_summaries(summary_axes, names_and_group, cluster_id_to_color,
                              bed_tracks=None):
    """Track uses genomic BED coordinates; admixture uses HOR counts per cluster."""
    bed_tracks = bed_tracks or []
    for ax, mode, chrom, intervals in summary_axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if mode == "track":
            start = min(i[0] for i in intervals)
            end = max(i[1] for i in intervals)
            for left, right, name in intervals:
                ax.add_patch(Rectangle((left, 0), right - left, 0.8,
                                      facecolor=cluster_id_to_color[names_and_group[name]],
                                      edgecolor="none"))
            for track_index, (_, bed_track) in enumerate(bed_tracks, start=1):
                for left, right, color in bed_track.get(chrom, []):
                    left, right = max(left, start), min(right, end)
                    if right > left:
                        ax.add_patch(Rectangle((left, -track_index), right - left, 0.8,
                                              facecolor=color, edgecolor="none"))
            ax.set_xlim(start, max(start + 1, end))
            ax.set_ylim(-len(bed_tracks) - 0.1, 0.9)
            if bed_tracks:
                ax.set_yticks([0.4 - i for i in range(1, len(bed_tracks) + 1)])
                ax.set_yticklabels([label for label, _ in bed_tracks], fontsize=5)
                ax.tick_params(axis="y", length=0, pad=2)
        else:
            counts = Counter(names_and_group[name] for _, _, name in intervals)
            left = 0.0
            for cluster, color in cluster_id_to_color.items():
                fraction = counts[cluster] / len(intervals)
                if fraction:
                    ax.add_patch(Rectangle((left, 0), fraction, 0.8,
                                          facecolor=color, edgecolor="none"))
                    left += fraction
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.1, 0.9)


def parse_bed_color(fields, fallback_color):
    if len(fields) >= 9:
        rgb_fields = fields[8].split(",")
        if len(rgb_fields) == 3:
            try:
                rgb = tuple(int(value) for value in rgb_fields)
            except ValueError:
                return fallback_color
            if all(0 <= value <= 255 for value in rgb):
                return tuple(value / 255 for value in rgb)
    return fallback_color


def read_bed_tracks(bed_files):
    if not bed_files:
        return []

    cmap = plt.get_cmap("tab20")
    tracks = []
    for bed_index, bed_file in enumerate(bed_files):
        intervals_by_chrom = {}
        fallback_color = cmap(bed_index % cmap.N)

        with open(bed_file) as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                fields = line.split()
                if len(fields) < 3:
                    raise ValueError(f"Bad BED line {line_number} in {bed_file}: expected at least 3 fields")

                try:
                    start = int(fields[1])
                    end = int(fields[2])
                except ValueError as exc:
                    raise ValueError(f"Bad BED coordinates on line {line_number} in {bed_file}") from exc

                chrom = fields[0]
                color = parse_bed_color(fields, fallback_color)
                intervals_by_chrom.setdefault(chrom, []).append((start, end, color))

        for chrom in intervals_by_chrom:
            intervals_by_chrom[chrom].sort(key=lambda x: (x[0], x[1]))

        tracks.append((Path(bed_file).name, intervals_by_chrom))

    return tracks


def draw_leaf_tip_group_markers(ax, dendr, hor_names, group_to_color):
    xlim = ax.get_xlim()
    marker_width = abs(xlim[0] - xlim[1]) * 0.2
    marker_height = 10

    for leaf_index, leaf_id in enumerate(dendr["leaves"]):
        name = hor_names[leaf_id]
        group = get_sequence_group_from_name(name)
        y_position = 10 * leaf_index
        ax.add_patch(
            Rectangle(
                xy=(-marker_width, y_position),
                width=marker_width,
                height=marker_height,
                facecolor=group_to_color[group],
                edgecolor="none",
                clip_on=False,
                zorder=10,
            )
        )


def process_and_plot(alignment_list, linkage_matrix, y_full, name_to_idx, n_clust, output_prefix, verbose,
                     mutation_img=None, leaf_order_top_to_bottom=None, sequence_group_colors=None,
                     coord_mutation_img=None, coord_hor_names=None, coord_bed_tracks=None,
                     plot_coord_mutations=False, mutation_width=1, hide_gaps=None,
                     right_panel_track=False, right_panel_admixture=False, right_panel_order=None):
    output_base, out_dirs = prepare_output_paths(output_prefix)
    if verbose:
        print(datetime.now(), "plotting1")

    sys.setrecursionlimit(max(sys.getrecursionlimit(), len(alignment_list) * 5))

    alignment_dict = {i[0]: i[1] for i in alignment_list}
    hor_names = [i[0] for i in alignment_list]
    fig, ax, summary_axes = create_plot_layout(
        hor_names, right_panel_track, right_panel_admixture, coord_bed_tracks, right_panel_order)

    clusters_input_order = fcluster_horhaps(linkage_matrix, n_clust)
    cluster_ids_input_order, _ = fcluster_labels_to_cluster_ids(clusters_input_order)
    actual_n_clust = len(set(cluster_ids_input_order))

    names_and_group = {name: cluster_id for name, cluster_id in zip(hor_names, cluster_ids_input_order)}
    cluster_id_to_color = get_cluster_id_to_color_for_k(actual_n_clust)

    link_color_func = build_link_color_func(
        linkage_matrix=linkage_matrix,
        leaf_cluster_ids=cluster_ids_input_order,
        cluster_id_to_color=cluster_id_to_color,
    )

    dendr = dendrogram(
        linkage_matrix,
        truncate_mode="none",
        color_threshold=0,
        above_threshold_color="black",
        link_color_func=link_color_func,
        no_labels=True,
        orientation="left",
        ax=ax[0],
    )
    group_to_color = get_sequence_group_to_color_from_file_or_palette(hor_names, sequence_group_colors)
    if group_to_color is not None:
        draw_leaf_tip_group_markers(ax[0], dendr, hor_names, group_to_color)

    if mutation_img is None or leaf_order_top_to_bottom is None:
        leaf_order_top_to_bottom = get_dendrogram_leaf_order(linkage_matrix)
        hor_names_sorted = [hor_names[i] for i in leaf_order_top_to_bottom]
        mutation_img, _ = build_mutation_image(alignment_list, hor_names_sorted, verbose, mutation_width, hide_gaps=hide_gaps)

    gap_regions = get_hidden_gap_regions(alignment_list, hide_gaps) if hide_gaps is not None and hide_gaps is not False else None
    draw_mutation_panel(ax[1], mutation_img, gap_regions)
    draw_horizontal_summaries(summary_axes, names_and_group, cluster_id_to_color, coord_bed_tracks)

    png_path = out_dirs["pngs"] / f"{output_base}_clade_plot.png"
    plt.savefig(png_path, bbox_inches="tight", dpi=700)
    plt.close()

    if plot_coord_mutations:
        if coord_hor_names is None:
            coord_hor_names = sorted(hor_names, key=coord_sort_key)
        if coord_mutation_img is None:
            coord_mutation_img, _ = build_mutation_image(alignment_list, coord_hor_names, verbose, mutation_width, hide_gaps=hide_gaps)

        fig, ax, summary_axes = create_plot_layout(
            hor_names, right_panel_track, right_panel_admixture, coord_bed_tracks, right_panel_order)

        dendrogram(
            linkage_matrix,
            truncate_mode="none",
            color_threshold=0,
            above_threshold_color="black",
            link_color_func=link_color_func,
            no_labels=True,
            orientation="left",
            ax=ax[0],
        )
        draw_mutation_panel(ax[1], coord_mutation_img, gap_regions)
        draw_horizontal_summaries(summary_axes, names_and_group, cluster_id_to_color, coord_bed_tracks)

        png_path = out_dirs["pngs"] / f"{output_base}_coord_plot.png"
        plt.savefig(png_path, bbox_inches="tight", dpi=700)
        plt.close()

    # write bed
    bed_path = out_dirs["beds"] / f"{output_base}_horhap.bed"
    with open(bed_path, "w") as f:
        for name in hor_names:
            horhap = names_and_group[name]
            color = cluster_id_to_color[horhap]
            color_rgb = ",".join([str(int(c * 255)) for c in color[:3]])

            stv, rest = name.split("::", 1)
            chrom, coords = rest.split(":", 1)
            start, end = coords.split("-", 1)

            out_name = f"{stv}::{horhap}"
            line = "\t".join([chrom, start, end, out_name, "100", "+", start, end, color_rgb])
            f.write(line + "\n")

    if verbose:
        print(datetime.now(), "writing horhap fastas/cons/divergence")

    # per horhap: consensus + divergence + write by-stv fastas
    horhap_alignments = {}
    horhap_consensuses = {}
    horhap_divergence_values = {}

    horhaps_uniq = [f"C{i}" for i in range(1, actual_n_clust + 1)]
    for horhap in horhaps_uniq:
        horhap_alignment = []
        for i_hor in hor_names:
            if names_and_group[i_hor] == horhap:
                horhap_alignment.append([i_hor, alignment_dict[i_hor]])

        horhap_alignments[horhap] = horhap_alignment
        horhap_consensuses[horhap] = get_export_consensus(horhap_alignment)

        names_subset = [n for n, _ in horhap_alignment]
        horhap_divergence_values[horhap] = get_hohrhap_divergence_from_pdist(
            names_subset, name_to_idx, y_full, verbose
        )

        by_stv = {}
        for name, seq in horhap_alignment:
            stv = name.split("::")[0]
            by_stv.setdefault(stv, []).append([name, seq])

        for stv in by_stv:
            if len(by_stv[stv]) == 1:
                by_stv[stv].append(by_stv[stv][0])

            fasta_path = out_dirs["fastas"] / f"{output_base}_{stv.replace('/', 'h')}::{horhap}.fa"
            with open(fasta_path, "w") as f:
                for name, seq in by_stv[stv]:
                    f.write(f">{name}\n{seq}\n")

    cons_path = out_dirs["cons"] / f"{output_base}_cons.fa"
    with open(cons_path, "w") as f:
        for name in horhap_consensuses:
            f.write(f">{name}\n{horhap_consensuses[name]}\n")

    divergence_path = out_dirs["divergence"] / f"{output_base}_divergence.tsv"
    with open(divergence_path, "w") as f:
        for name in horhap_divergence_values:
            f.write(f"{name}\t{horhap_divergence_values[name]}\n")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Parse saved distance/linkage .npz, cluster, plot, and write horhap outputs"
    )

    parser.add_argument(
        "--alignment",
        "-a",
        type=str,
        required=True,
        help="Path to the input alignment fasta file. Required header format stv::chr:start-end",
    )

    parser.add_argument(
        "--dist_npz",
        "-d",
        type=str,
        required=True,
        help="Path to .npz produced by 01_make_dist.py (must contain y, Z, names)",
    )

    parser.add_argument("--output_prefix", "-o", type=str, required=True, help="Prefix for output files")

    parser.add_argument(
        "--number_of_horhaps",
        "-k",
        type=int,
        default=None,
        help="Number of horhaps. Otherwise selected by max_horhap_size or all k=2..20",
    )

    parser.add_argument(
        "--max_horhap_size",
        "-m",
        type=float,
        default=None,
        help="If k not set, choose smallest k where largest horhap < m (fraction). Else do all k=2..20",
    )

    parser.add_argument(
        "--sequence_group_colors",
        "--group_colors",
        type=str,
        default=None,
        help="Optional TSV with sequence group colors: group<TAB>r,g,b. Used for the dendrogram leaf-tip track.",
    )

    parser.add_argument(
        "--plot_coord_mutations",
        action="store_true",
        help="Also write a coordinate-sorted mutation plot.",
    )

    parser.add_argument(
        "--coord_bed",
        action="append",
        default=[],
        help="Optional BED annotation below each horizontal coordinate track. Requires "
             "--right-panel-track or --right-panel-both. Can be used multiple times.",
    )

    parser.add_argument(
        "--right-panel-track", "--right_panel_track", action="store_true",
        help="Show horizontal horhap tracks per assembly/chromosome using BED coordinates.",
    )
    parser.add_argument(
        "--right-panel-admixture", "--right_panel_admixture", action="store_true",
        help="Show horizontal cluster proportions per assembly/chromosome, weighted by HOR count.",
    )
    parser.add_argument(
        "--right-panel-both", "--right_panel_both", action="store_true",
        help="Stack coordinate tracks above admixture bars under one sample name. Default: no right panel.",
    )

    order_options = parser.add_mutually_exclusive_group()
    order_options.add_argument(
        "--right-panel-order", "--right_panel_order", nargs="+", metavar="CONTIG",
        help="Order right-panel samples by these exact contig/chromosome names. "
             "Unlisted samples follow alphabetically; alignment row order is unchanged.",
    )
    order_options.add_argument(
        "--right-panel-order-file", "--right_panel_order_file", metavar="FILE",
        help="Read right-panel order from a text file with one exact contig/chromosome name per line.",
    )

    parser.add_argument(
        "--mutation_width",
        type=int,
        default=1,
        help="Width of plotted mutations in alignment columns (positive odd integer; default: 1).",
    )

    parser.add_argument(
        "--hide_gaps", "--hide-gaps", nargs="?", const=50.0, type=gap_percentage,
        metavar="PERCENT",
        help="Collapse gapped plot columns at or above PERCENT (0–100, default 50 "
             "when supplied without a value). One triangle marks each run.",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Turn off logs (verbosity ON by default)")

    args = parser.parse_args()
    verbose = not args.quiet
    right_panel_track = args.right_panel_track or args.right_panel_both
    right_panel_admixture = args.right_panel_admixture or args.right_panel_both
    right_panel_order = args.right_panel_order
    if args.right_panel_order_file:
        try:
            with open(args.right_panel_order_file) as order_file:
                right_panel_order = [line.strip() for line in order_file if line.strip()]
        except OSError as exc:
            parser.error(f"Cannot read right-panel order file: {exc}")
    if args.coord_bed and not right_panel_track:
        parser.error("--coord_bed requires --right-panel-track or --right-panel-both")

    if args.mutation_width < 1 or args.mutation_width % 2 == 0:
        parser.error("--mutation_width must be a positive odd integer")

    if verbose:
        print(datetime.now(), "started")

    # load npz with pdist + linkage + names order
    z = np.load(args.dist_npz, allow_pickle=True)
    if "Z" not in z or "y" not in z or "names" not in z:
        raise ValueError("dist_npz must contain arrays: y, Z, names")

    y_full = z["y"]
    linkage_matrix = z["Z"]
    names_saved = list(z["names"])

    # read alignment and reorder to match names_saved
    alignment_list_raw = read_alignment_fasta(args.alignment)
    seq_map = {h: s for h, s in alignment_list_raw}

    missing = [h for h in names_saved if h not in seq_map]
    if missing:
        raise ValueError(f"These names exist in dist_npz but not in FASTA: {missing[:5]} ... total={len(missing)}")

    alignment_list = [[h, seq_map[h]] for h in names_saved]

    # mapping for divergence-from-pdist
    name_to_idx = {name: i for i, name in enumerate(names_saved)}

    # plot mutation matrix once in fixed dendrogram order; reuse for all k
    if verbose:
        print(datetime.now(), "precomputing mutation matrix")
    leaf_order_top_to_bottom = get_dendrogram_leaf_order(linkage_matrix)
    hor_names = [i[0] for i in alignment_list]
    hor_names_sorted = [hor_names[i] for i in leaf_order_top_to_bottom]
    mutation_img, _ = build_mutation_image(
        alignment_list, hor_names_sorted, verbose, args.mutation_width, hide_gaps=args.hide_gaps
    )

    coord_hor_names = None
    coord_mutation_img = None
    coord_bed_tracks = read_bed_tracks(args.coord_bed)
    if args.plot_coord_mutations:
        if verbose:
            print(datetime.now(), "precomputing coordinate-sorted mutation matrix")
        coord_hor_names = sorted(hor_names, key=coord_sort_key)
        coord_mutation_img, _ = build_mutation_image(
            alignment_list, coord_hor_names, verbose, args.mutation_width, hide_gaps=args.hide_gaps
        )

    # plot maps of different k (2..20)
    #plot_maps_of_few_k(linkage_matrix, args.output_prefix, verbose)

    # run chosen k mode
    if args.number_of_horhaps:
        n_clust = args.number_of_horhaps
        process_and_plot(
            alignment_list,
            linkage_matrix,
            y_full,
            name_to_idx,
            n_clust,
            args.output_prefix,
            verbose,
            mutation_img=mutation_img,
            leaf_order_top_to_bottom=leaf_order_top_to_bottom,
            sequence_group_colors=args.sequence_group_colors,
            coord_mutation_img=coord_mutation_img,
            coord_hor_names=coord_hor_names,
            coord_bed_tracks=coord_bed_tracks,
            plot_coord_mutations=args.plot_coord_mutations,
            mutation_width=args.mutation_width,
            hide_gaps=args.hide_gaps,
            right_panel_track=right_panel_track,
            right_panel_admixture=right_panel_admixture,
            right_panel_order=right_panel_order,
        )

    elif args.max_horhap_size:
        n_clust = None
        if verbose:
            print("k", "loc_score", "horhap_sizes", sep="\t")

        for k in range(2, 21):
            clusters = fcluster_horhaps(linkage_matrix, k)
            loc_score = localization_score(clusters)
            sizes = horhap_size_ratios(clusters)

            if verbose:
                print(k, loc_score, sizes, sep="\t")

            if sizes[0] < args.max_horhap_size:
                n_clust = k
                break

        if n_clust is None:
            n_clust = 20

        process_and_plot(
            alignment_list,
            linkage_matrix,
            y_full,
            name_to_idx,
            n_clust,
            args.output_prefix,
            verbose,
            mutation_img=mutation_img,
            leaf_order_top_to_bottom=leaf_order_top_to_bottom,
            sequence_group_colors=args.sequence_group_colors,
            coord_mutation_img=coord_mutation_img,
            coord_hor_names=coord_hor_names,
            coord_bed_tracks=coord_bed_tracks,
            plot_coord_mutations=args.plot_coord_mutations,
            mutation_width=args.mutation_width,
            hide_gaps=args.hide_gaps,
            right_panel_track=right_panel_track,
            right_panel_admixture=right_panel_admixture,
            right_panel_order=right_panel_order,
        )

    else:
        for k in range(2, 21):
            if verbose:
                print(datetime.now(), "k =", k)
            process_and_plot(
                alignment_list,
                linkage_matrix,
                y_full,
                name_to_idx,
                k,
                f"k{k}_{args.output_prefix}",
                verbose,
                mutation_img=mutation_img,
                leaf_order_top_to_bottom=leaf_order_top_to_bottom,
                sequence_group_colors=args.sequence_group_colors,
                coord_mutation_img=coord_mutation_img,
                coord_hor_names=coord_hor_names,
                coord_bed_tracks=coord_bed_tracks,
                plot_coord_mutations=args.plot_coord_mutations,
                mutation_width=args.mutation_width,
                hide_gaps=args.hide_gaps,
                right_panel_track=right_panel_track,
                right_panel_admixture=right_panel_admixture,
                right_panel_order=right_panel_order,
            )


if __name__ == "__main__":
    main()
