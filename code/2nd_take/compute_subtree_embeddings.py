import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


FEATURE_COLUMNS: Tuple[str, ...] = (
    "cell_type",
    "area",
    "ecc",
    "solidity",
    "aspect",
    "entropy",
    "CV",
    "clump_count",
    "clump_density",
    "clump_dominance",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute h-hop subtree-style graph embeddings for every cell in preprocessed patch CSVs."
    )
    parser.add_argument(
        "--input-root",
        default="/home/jy6923/Qgraph/data/breast/internal/preprocessed/16patch",
        help="Root directory that contains slide folders and patch CSV files.",
    )
    parser.add_argument(
        "--output-root",
        default="/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch",
        help="Root directory where mirrored slide/patch CSV outputs will be written.",
    )
    parser.add_argument(
        "--depth-h",
        type=int,
        default=2,
        help="Graph propagation depth h.",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=30,
        help="Number of nearest neighbors used to build the patch-local graph.",
    )
    parser.add_argument(
        "--weight-mode",
        choices=["gaussian", "inverse_distance", "uniform"],
        default="gaussian",
        help="Edge-weight function applied on Euclidean distance in patch coordinates.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Gaussian-kernel coefficient in exp(-alpha * distance^2).",
    )
    parser.add_argument(
        "--save-all-depths",
        action="store_true",
        help="If set, save embeddings for k=0..h instead of only the final h-step embedding.",
    )
    parser.add_argument(
        "--save-subtree-size",
        action="store_true",
        help="If set, save the size of each root-centered h-hop subtree.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional debug cap on the number of patch CSV files to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs instead of skipping them.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N processed patch files.",
    )
    return parser.parse_args()


def safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_float(value: float) -> str:
    return f"{float(value):.8f}"

def iter_patch_csvs(input_root: Path, max_files: Optional[int] = None) -> Iterable[Path]:
    count = 0
    for patch_csv in sorted(input_root.rglob("*.csv")):
        if patch_csv.name == "normalization_metadata.csv":
            continue
        yield patch_csv
        count += 1
        if max_files is not None and count >= max_files:
            return


def load_patch_rows(patch_csv: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(patch_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def rows_to_arrays(rows: Sequence[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(
        [[safe_float(row.get("x")), safe_float(row.get("y"))] for row in rows],
        dtype=np.float32,
    )
    features = np.asarray(
        [
            [
                safe_float(row.get(column))
                for column in FEATURE_COLUMNS
            ]
            for row in rows
        ],
        dtype=np.float32,
    )
    return coords, features


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    diffs = coords[:, None, :] - coords[None, :, :]
    squared = np.sum(diffs * diffs, axis=-1, dtype=np.float32)
    return np.sqrt(np.maximum(squared, 0.0), dtype=np.float32)


def raw_edge_weight(distance: float, mode: str, alpha: float) -> float:
    if mode == "uniform":
        return 1.0
    if mode == "inverse_distance":
        return 1.0 / max(distance, 1e-6)
    return math.exp(-alpha * distance * distance)


def build_weight_matrix(
    coords: np.ndarray,
    num_neighbors: int,
    weight_mode: str,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    num_nodes = int(coords.shape[0])
    weights = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)

    if num_nodes <= 1:
        metadata = {
            "alpha": float(alpha),
            "num_nodes": num_nodes,
            "num_neighbors": 0,
        }
        return weights, adjacency, metadata

    k = max(1, min(int(num_neighbors), num_nodes - 1))
    distances = pairwise_distances(coords)
    order = np.argsort(distances, axis=1)
    neighbor_index = order[:, 1 : k + 1]
    selected_distances = np.take_along_axis(distances, neighbor_index, axis=1)

    raw = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes):
        for j, distance in zip(neighbor_index[i], selected_distances[i]):
            weight = raw_edge_weight(float(distance), weight_mode, alpha)
            if weight > raw[i, j]:
                raw[i, j] = weight
            if weight > raw[j, i]:
                raw[j, i] = weight

    adjacency = raw > 0
    row_sums = raw.sum(axis=1, keepdims=True)
    np.divide(raw, row_sums, out=weights, where=row_sums > 0)

    metadata = {
        "alpha": float(alpha),
        "num_nodes": num_nodes,
        "num_neighbors": k,
    }
    return weights, adjacency, metadata


def propagate_embeddings(features: np.ndarray, weights: np.ndarray, depth_h: int) -> List[np.ndarray]:
    history = [features.astype(np.float32, copy=True)]
    current = history[0]
    for _ in range(depth_h):
        current = current + weights @ current
        history.append(current.astype(np.float32, copy=False))
    return history


def build_adjacency_lists(adjacency: np.ndarray) -> List[np.ndarray]:
    return [np.flatnonzero(adjacency[row_index]) for row_index in range(adjacency.shape[0])]


def compute_subtree_sizes(adjacency_lists: Sequence[np.ndarray], depth_h: int) -> np.ndarray:
    sizes = np.zeros(len(adjacency_lists), dtype=np.int32)
    for root_index in range(len(adjacency_lists)):
        visited = {root_index}
        frontier = deque([(root_index, 0)])
        while frontier:
            node_index, depth = frontier.popleft()
            if depth >= depth_h:
                continue
            for neighbor_index in adjacency_lists[node_index]:
                neighbor = int(neighbor_index)
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                frontier.append((neighbor, depth + 1))
        sizes[root_index] = len(visited)
    return sizes


def output_fieldnames(
    original_fieldnames: Sequence[str],
    depth_h: int,
    save_all_depths: bool,
    save_subtree_size: bool,
) -> List[str]:
    fieldnames = list(original_fieldnames)
    if save_all_depths:
        depths = range(depth_h + 1)
    else:
        depths = [depth_h]

    for depth in depths:
        for column in FEATURE_COLUMNS:
            fieldnames.append(f"subtree_h{depth}_{column}")

    fieldnames.append("graph_degree")
    if save_subtree_size:
        fieldnames.append(f"subtree_size_h{depth_h}")
    return fieldnames


def enrich_rows(
    rows: List[Dict[str, str]],
    history: Sequence[np.ndarray],
    adjacency_lists: Sequence[np.ndarray],
    depth_h: int,
    save_all_depths: bool,
    save_subtree_size: bool,
) -> List[Dict[str, str]]:
    subtree_sizes = compute_subtree_sizes(adjacency_lists, depth_h) if save_subtree_size else None
    if save_all_depths:
        depths = range(depth_h + 1)
    else:
        depths = [depth_h]

    for row_index, row in enumerate(rows):
        for depth in depths:
            embedding = history[depth][row_index]
            for feature_index, column in enumerate(FEATURE_COLUMNS):
                row[f"subtree_h{depth}_{column}"] = format_float(embedding[feature_index])

        row["graph_degree"] = str(len(adjacency_lists[row_index]))
        if subtree_sizes is not None:
            row[f"subtree_size_h{depth_h}"] = str(int(subtree_sizes[row_index]))
    return rows


def write_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def process_patch(
    patch_csv: Path,
    input_root: Path,
    output_root: Path,
    depth_h: int,
    num_neighbors: int,
    weight_mode: str,
    alpha: float,
    save_all_depths: bool,
    save_subtree_size: bool,
    overwrite: bool,
) -> Dict[str, object]:
    relative_path = patch_csv.relative_to(input_root)
    output_csv = output_root / relative_path
    if output_csv.exists() and not overwrite:
        return {
            "patch_csv": str(patch_csv),
            "output_csv": str(output_csv),
            "status": "skipped_existing",
            "num_cells": None,
        }

    rows, original_fieldnames = load_patch_rows(patch_csv)
    coords, features = rows_to_arrays(rows)
    weights, adjacency, metadata = build_weight_matrix(
        coords=coords,
        num_neighbors=num_neighbors,
        weight_mode=weight_mode,
        alpha=alpha,
    )
    history = propagate_embeddings(features=features, weights=weights, depth_h=depth_h)
    adjacency_lists = build_adjacency_lists(adjacency)
    enriched_rows = enrich_rows(
        rows=rows,
        history=history,
        adjacency_lists=adjacency_lists,
        depth_h=depth_h,
        save_all_depths=save_all_depths,
        save_subtree_size=save_subtree_size,
    )
    fieldnames = output_fieldnames(
        original_fieldnames=original_fieldnames,
        depth_h=depth_h,
        save_all_depths=save_all_depths,
        save_subtree_size=save_subtree_size,
    )
    write_rows(output_csv, fieldnames, enriched_rows)

    return {
        "patch_csv": str(patch_csv),
        "output_csv": str(output_csv),
        "status": "written",
        "num_cells": int(features.shape[0]),
        "alpha": metadata["alpha"],
        "num_neighbors": metadata["num_neighbors"],
    }


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()

    if output_root == input_root or input_root in output_root.parents:
        raise ValueError("output_root must not be the same as or be placed inside input_root.")

    patch_files = list(iter_patch_csvs(input_root, max_files=args.max_files))
    output_root.mkdir(parents=True, exist_ok=True)

    metadata = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "depth_h": args.depth_h,
        "num_neighbors": args.num_neighbors,
        "weight_mode": args.weight_mode,
        "alpha": args.alpha,
        "save_all_depths": args.save_all_depths,
        "save_subtree_size": args.save_subtree_size,
        "feature_columns": list(FEATURE_COLUMNS),
        "assumption": (
            "Patch-local undirected kNN graph on x,y coordinates. "
            "Edge weights are distance-based, symmetrized, and row-normalized. "
            "Global h-step propagation on the patch graph yields the same root embedding "
            "as per-node h-hop subtree propagation for this linear update."
        ),
    }
    with open(output_root / "embedding_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    processed = 0
    written = 0
    skipped = 0
    total_cells = 0

    for patch_csv in patch_files:
        result = process_patch(
            patch_csv=patch_csv,
            input_root=input_root,
            output_root=output_root,
            depth_h=args.depth_h,
            num_neighbors=args.num_neighbors,
            weight_mode=args.weight_mode,
            alpha=args.alpha,
            save_all_depths=args.save_all_depths,
            save_subtree_size=args.save_subtree_size,
            overwrite=args.overwrite,
        )
        processed += 1
        if result["status"] == "written":
            written += 1
            total_cells += int(result["num_cells"])
        else:
            skipped += 1

        if processed % max(args.progress_every, 1) == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "processed_patches": processed,
                        "written_patches": written,
                        "skipped_patches": skipped,
                        "total_cells": total_cells,
                        "last_patch": result["patch_csv"],
                    }
                )
            )

    print(
        json.dumps(
            {
                "event": "finished",
                "processed_patches": processed,
                "written_patches": written,
                "skipped_patches": skipped,
                "total_cells": total_cells,
                "output_root": str(output_root),
            }
        )
    )


if __name__ == "__main__":
    main()
