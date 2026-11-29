"""Compare the first and last ranked documents for a query."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from bigram_search import preprocessing
from visualize_and_compare_vectors import draw_heatmap, load_texts, load_vectors


COUNT_COLORS = ListedColormap(["#ffffff", "#36a657", "#ffe052", "#ffbc32", "#ff8a24", "#f34e27"])
COUNT_NORM = BoundaryNorm(np.arange(-0.5, 6.5), COUNT_COLORS.N, clip=True)
COUNT_LABELS = ["0", "1", "2", "3", "4", "5+"]
DIFFERENCE_COLORS = ListedColormap(["#27924b", "#69aa38", "#a8c832", "#ffe052", "#ffbc32"])
DIFFERENCE_NORM = BoundaryNorm(np.arange(6), DIFFERENCE_COLORS.N, clip=True)
EXCLUSIVE_COLOR = "#65001a"
EXACT_MATCH_COLOR = "#07542b"
VIEW_AZIMUTH = -56


def bigram_counts(text, alphabet):
    """Count bigrams with the same preprocessing used to create the vectors."""
    character_index = {character: index for index, character in enumerate(alphabet)}
    counts = np.zeros((len(alphabet), len(alphabet)), dtype=int)
    for word in preprocessing(text).split():
        for first, second in zip(word, word[1:]):
            counts[character_index[first], character_index[second]] += 1
    return counts


def rank_collection(query, vectors, document_norms):
    """Rank the entire collection by cosine similarity."""
    query = np.asarray(query, dtype=np.float64)
    norms = document_norms * np.linalg.norm(query)
    scores = np.divide(vectors @ query, norms, out=np.zeros(len(vectors)), where=norms != 0)
    scores = np.clip(scores, 0, 1)
    order = np.argsort(-scores, kind="stable")
    return scores, order


def match_bigram_totals(query_counts, document_counts):
    """Scale the longer text down to the shorter text's bigram total."""
    query_total = query_counts.sum()
    document_total = document_counts.sum()
    if not query_total or not document_total:
        return query_counts, document_counts
    common_total = min(query_total, document_total)
    return query_counts * (common_total / query_total), document_counts * (common_total / document_total)


def active_coordinates(matrices, alphabet):
    """Keep the same nonempty rows and columns for both comparisons."""
    occupied = np.any(np.asarray(matrices) != 0, axis=0)
    rows = np.flatnonzero(occupied.any(axis=1))
    columns = np.flatnonzero(occupied.any(axis=0))
    if not rows.size:
        rows = columns = np.arange(len(alphabet))
    return rows, columns


def draw_difference(axis, query_counts, document_counts, first_chars, second_chars, height_limit):
    """Draw differences as bars and exact positive matches as flat tiles."""
    difference = np.abs(query_counts - document_counts)
    exclusive = (query_counts == 0) != (document_counts == 0)
    exact_match = np.isclose(query_counts, document_counts, rtol=0, atol=1e-12) & (query_counts > 0) & (document_counts > 0)
    difference[exact_match] = 0
    rows, columns = np.nonzero((difference > 0) | exact_match)
    heights = difference[rows, columns]
    # For example, any difference greater than 1 and at most 2 uses the second color.
    color_indices = np.clip(np.ceil(heights).astype(int) - 1, 0, 4)
    colors = DIFFERENCE_COLORS(color_indices)
    colors[exclusive[rows, columns]] = to_rgba(EXCLUSIVE_COLOR)
    colors[exact_match[rows, columns]] = to_rgba(EXACT_MATCH_COLOR)
    # Order the footprints from far to near. The y-axis runs in reverse.
    azimuth = np.deg2rad(VIEW_AZIMUTH)
    depth = columns * np.cos(azimuth) - rows * np.sin(azimuth)
    for zorder, index in enumerate(np.argsort(depth, kind="stable"), start=3):
        axis.bar3d(columns[index] - 0.5, rows[index] - 0.5, 0,
                   1, 1, heights[index], color=colors[index], shade=False, zorder=zorder,
                   edgecolor=(0.08, 0.12, 0.23, 0.24), linewidth=0.16)
    axis.set_xticks(range(len(second_chars)), second_chars, fontsize=6)
    axis.set_yticks(range(len(first_chars)), first_chars, fontsize=6)
    axis.set(xlim=(-0.5, len(second_chars) - 0.5), ylim=(len(first_chars) - 0.5, -0.5),
             zlim=(0, height_limit), xlabel="Second character", ylabel="First character",
             zlabel="Length-adjusted difference")
    axis.zaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.tick_params(axis="z", labelsize=8)
    axis.view_init(elev=55, azim=VIEW_AZIMUTH, roll=0)
    axis.set_proj_type("ortho")
    longest_side = max(len(first_chars), len(second_chars))
    axis.set_box_aspect((len(second_chars), len(first_chars), 0.65 * longest_side))


def save_png(figure, path):
    """Write a complete PNG before replacing the destination file."""
    path = path.absolute()
    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as file:
            temporary_path = Path(file.name)
            figure.savefig(file, format="png", dpi=180)
        temporary_path.replace(path)
    except OSError as error:
        raise SystemExit(
            f"Could not save PNG to {path}: {error}\n"
            "Try a different writable folder with --output-dir."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_comparison(path, query_id, alphabet, matches, query_text):
    query_matrix = bigram_counts(query_text, alphabet)
    document_matrices = [bigram_counts(text, alphabet) for _, _, _, text in matches]
    rows, columns = active_coordinates([query_matrix, *document_matrices], alphabet)
    first_chars = [alphabet[i] for i in rows]
    second_chars = [alphabet[i] for i in columns]
    selection = np.ix_(rows, columns)
    query_counts = query_matrix[selection]
    document_counts = [matrix[selection] for matrix in document_matrices]
    adjusted_pairs = [match_bigram_totals(query_counts, counts) for counts in document_counts]
    difference_limit = max(1.0, *(float(np.abs(q - d).max()) for q, d in adjusted_pairs))

    texts = [fill(text, 61) for text in [query_text, *(match[3] for match in matches)]]
    top_text_height = 0.35 + 0.15 * max(t.count("\n") + 1 for t in texts[:2])
    bottom_text_height = 0.35 + 0.15 * (texts[2].count("\n") + 1)
    figure = plt.figure(figsize=(17, 10.6 + top_text_height + bottom_text_height))
    grid = figure.add_gridspec(
        4, 5, width_ratios=[1, 1, 0.055, 1.35, 0.05],
        height_ratios=[4.6, top_text_height, 4.6, bottom_text_height],
        left=0.065, right=0.93, bottom=0.04, top=0.875, hspace=0.38, wspace=0.34,
    )
    figure.suptitle(f"Query {query_id} · First and last ranked documents", y=0.969,
                    fontsize=21, weight="bold")
    figure.text(0.5, 0.929, "Bar height shows the absolute difference after adjusting for text length",
                ha="center", fontsize=12)

    query_axis = figure.add_subplot(grid[0, 0])
    image = draw_heatmap(query_axis, query_matrix, alphabet, f"Query {query_id}", 5, cmap=COUNT_COLORS)
    image.set_norm(COUNT_NORM)
    count_bar = figure.colorbar(image, cax=figure.add_subplot(grid[:, 2]),
                               label="Bigram count", ticks=range(len(COUNT_LABELS)))
    count_bar.set_ticklabels(COUNT_LABELS)
    difference_scale = plt.cm.ScalarMappable(norm=DIFFERENCE_NORM, cmap=DIFFERENCE_COLORS)
    difference_bar = figure.colorbar(difference_scale, cax=figure.add_subplot(grid[:, 4]),
                                    label="Shared bigram difference", ticks=np.arange(5) + 0.5)
    difference_bar.set_ticklabels(["(0, 1]", "(1, 2]", "(2, 3]", "(3, 4]", ">4"])

    figure.legend(handles=[
        Patch(facecolor=EXACT_MATCH_COLOR, label="Same positive adjusted count"),
        Patch(facecolor=EXCLUSIVE_COLOR, label="Present in only one text"),
    ], loc="upper right", bbox_to_anchor=(0.932, 0.92), frameon=False, fontsize=9, ncol=2)

    for i, (match, matrix, (query_adjusted, document_adjusted)) in enumerate(
        zip(matches, document_matrices, adjusted_pairs)
    ):
        rank, document_id, score, _ = match
        row = 2 * i
        document_axis = figure.add_subplot(grid[row, 1])
        rank_label = f"{rank:,}"
        title = f"Rank {rank_label} · Document {document_id}\nCosine similarity {score:.6f}"
        image = draw_heatmap(document_axis, matrix, alphabet, title, 5, cmap=COUNT_COLORS)
        image.set_norm(COUNT_NORM)
        difference_axis = figure.add_subplot(grid[row, 3], projection="3d", computed_zorder=False)
        draw_difference(difference_axis, query_adjusted, document_adjusted,
                        first_chars, second_chars, difference_limit)
        difference_axis.set_title(f"3D difference · Rank {rank_label}", fontsize=12)

    for row, column, text in ((1, 0, texts[0]), (1, 1, texts[1]), (3, 1, texts[2])):
        axis = figure.add_subplot(grid[row, column])
        axis.set_axis_off()
        axis.text(0, 1, text, va="top", fontsize=7.5, family="monospace", parse_math=False)
    try:
        save_png(figure, path)
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory containing the TREC files and results (default: current directory)",
    )
    parser.add_argument("--query-id", help="Plot only this query (default: all queries)")
    parser.add_argument("--output", type=Path, help="PNG path for a single query")
    parser.add_argument("--output-dir", type=Path, default=Path("results/bigram_images"))
    args = parser.parse_args()
    results = args.data_dir / "results"
    alphabet, queries = load_vectors(results / "queries_vectors.npz")
    document_alphabet, documents = load_vectors(results / "collection_vectors.npz")
    if alphabet != document_alphabet or not documents:
        parser.error("The collection is empty or the alphabets do not match.")
    if args.query_id is not None and args.query_id not in queries:
        parser.error(f"Query {args.query_id} was not found.")
    if args.output is not None and args.query_id is None:
        parser.error("--output requires --query-id. Use --output-dir for all queries.")

    query_ids = [args.query_id] if args.query_id is not None else list(queries)
    document_ids = list(documents)
    vectors = np.asarray(list(documents.values()), dtype=np.float64)
    document_norms = np.linalg.norm(vectors, axis=1)
    matches_by_query = {}
    matched_ids = set()
    for query_id in query_ids:
        scores, order = rank_collection(queries[query_id], vectors, document_norms)
        first, last = order[[0, -1]]
        matches = [(1, document_ids[first], scores[first]),
                   (len(order), document_ids[last], scores[last])]
        matches_by_query[query_id] = matches
        matched_ids.update(document_id for _, document_id, _ in matches)

    query_texts = load_texts(args.data_dir / "iis1_queries.trec", set(query_ids))
    document_texts = load_texts(args.data_dir / "iis1_collection.trec", matched_ids)
    for query_id in query_ids:
        matches = [
            (rank, document_id, score, document_texts[document_id])
            for rank, document_id, score in matches_by_query[query_id]
        ]
        path = args.output or args.output_dir / f"query_{query_id}_rank_extremes.png"
        save_comparison(path, query_id, alphabet, matches, query_texts[query_id])
        print(f"Query {query_id}: {path.name}", flush=True)
    output_dir = args.output.parent if args.output else args.output_dir
    print(f"Saved {len(query_ids)} plots in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
