import argparse
import csv
import json
import re
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


GLOBAL_METADATA_FILENAME = "global_kmeans_metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select representative patient subgraphs by clustering subtree embeddings "
            "either per patient or globally across all patients."
        )
    )
    parser.add_argument(
        "--raw-root",
        default="/home/jy6923/Qgraph/data/breast/internal/raw/16patch",
        help="Root containing per-slide raw patch CSVs.",
    )
    parser.add_argument(
        "--graph-root",
        default="/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch",
        help="Root containing per-slide graph feature CSVs with subtree_h* columns.",
    )
    parser.add_argument(
        "--output-root",
        default="/home/jy6923/Qgraph/results/4th/kmeans_all_patient",
        help="Root where selected subgraph CSVs will be written.",
    )
    parser.add_argument(
        "--cluster-scope",
        choices=["global", "patient"],
        default="global",
        help="Whether to run k-means across all patients or separately inside each patient.",
    )
    parser.add_argument(
        "--feature-prefix",
        default="subtree_h2_",
        help="Prefix of subtree feature columns used for clustering.",
    )
    parser.add_argument(
        "--depth-h",
        type=int,
        default=None,
        help="Subgraph hop depth. If omitted, parse it from feature-prefix like subtree_h2_.",
    )
    parser.add_argument(
        "--k",
        type=int,
        required=True,
        help="Number of clusters to use.",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=30,
        help="Patch-local kNN degree used to rebuild h-hop subgraphs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for k-means initialization.",
    )
    parser.add_argument(
        "--kmeans-max-iter",
        type=int,
        default=100,
        help="Maximum number of k-means iterations.",
    )
    parser.add_argument(
        "--kmeans-batch-size",
        type=int,
        default=65536,
        help="Batch size for cluster assignment over large feature matrices.",
    )
    parser.add_argument(
        "--kmeans-init-sample",
        type=int,
        default=50000,
        help="Maximum number of feature vectors used for k-means++ initialization.",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Optional debug cap on the number of patient folders to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing patient outputs instead of skipping them.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress every N processed patients.",
    )
    return parser.parse_args()


def safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_csv_rows(csv_path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def parse_depth_from_prefix(feature_prefix: str) -> int:
    match = re.search(r"subtree_h(\d+)_", feature_prefix)
    if not match:
        raise ValueError(
            f"Could not infer depth-h from feature prefix '{feature_prefix}'. "
            "Please pass --depth-h explicitly."
        )
    return int(match.group(1))


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    diffs = coords[:, None, :] - coords[None, :, :]
    squared = np.sum(diffs * diffs, axis=-1, dtype=np.float32)
    return np.sqrt(np.maximum(squared, 0.0), dtype=np.float32)


def build_symmetric_knn_adjacency(coords: np.ndarray, num_neighbors: int) -> List[np.ndarray]:
    num_nodes = int(coords.shape[0])
    if num_nodes <= 1:
        return [np.asarray([], dtype=np.int32) for _ in range(num_nodes)]

    k = max(1, min(int(num_neighbors), num_nodes - 1))
    distances = pairwise_distances(coords)
    order = np.argsort(distances, axis=1)
    neighbor_index = order[:, 1 : k + 1]

    adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
    for i in range(num_nodes):
        adjacency[i, neighbor_index[i]] = True
        adjacency[neighbor_index[i], i] = True

    return [np.flatnonzero(adjacency[row_index]).astype(np.int32) for row_index in range(num_nodes)]


def bfs_subgraph(
    adjacency_lists: Sequence[np.ndarray],
    root_index: int,
    depth_h: int,
) -> Tuple[List[int], Dict[int, int]]:
    visited = {int(root_index)}
    hop_distance = {int(root_index): 0}
    frontier = deque([int(root_index)])

    while frontier:
        node_index = frontier.popleft()
        node_depth = hop_distance[node_index]
        if node_depth >= depth_h:
            continue
        for neighbor_index in adjacency_lists[node_index]:
            neighbor = int(neighbor_index)
            if neighbor in visited:
                continue
            visited.add(neighbor)
            hop_distance[neighbor] = node_depth + 1
            frontier.append(neighbor)

    ordered = sorted(visited, key=lambda index: (hop_distance[index], index))
    return ordered, hop_distance


def extract_subtree_columns(fieldnames: Sequence[str], feature_prefix: str) -> List[str]:
    columns = [column for column in fieldnames if column.startswith(feature_prefix)]
    if not columns:
        raise ValueError(f"No columns starting with '{feature_prefix}' found.")
    return columns


def iter_patient_ids(graph_root: Path, max_patients: Optional[int]) -> Sequence[str]:
    patient_ids = [path.name for path in sorted(graph_root.iterdir()) if path.is_dir()]
    if max_patients is not None:
        return patient_ids[:max_patients]
    return patient_ids


def load_patient_feature_matrix(
    graph_root: Path,
    patient_id: str,
    feature_prefix: str,
) -> Tuple[np.ndarray, List[str]]:
    patient_dir = graph_root / patient_id
    if not patient_dir.exists():
        raise FileNotFoundError(f"Missing graph directory for {patient_id}.")

    chunks: List[np.ndarray] = []
    subtree_columns: Optional[List[str]] = None
    for graph_csv in sorted(patient_dir.glob("*.csv")):
        rows, fieldnames = load_csv_rows(graph_csv)
        if not rows:
            continue
        if subtree_columns is None:
            subtree_columns = extract_subtree_columns(fieldnames, feature_prefix)
        matrix = np.asarray(
            [
                [safe_float(row.get(column)) for column in subtree_columns]
                for row in rows
            ],
            dtype=np.float32,
        )
        chunks.append(matrix)

    if subtree_columns is None:
        raise ValueError(f"No valid graph CSVs found for patient {patient_id}.")
    if not chunks:
        return np.zeros((0, len(subtree_columns)), dtype=np.float32), subtree_columns
    return np.vstack(chunks).astype(np.float32), subtree_columns


def gather_patient_bundle(
    raw_root: Path,
    graph_root: Path,
    patient_id: str,
    feature_prefix: str,
    num_neighbors: int,
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]], List[str], List[str], List[str], np.ndarray]:
    raw_patient_dir = raw_root / patient_id
    graph_patient_dir = graph_root / patient_id
    if not raw_patient_dir.exists() or not graph_patient_dir.exists():
        raise FileNotFoundError(f"Missing patient directory for {patient_id}.")

    entries: List[Dict[str, object]] = []
    patch_cache: Dict[str, Dict[str, object]] = {}
    raw_fieldnames: Optional[List[str]] = None
    subtree_columns: Optional[List[str]] = None
    graph_extra_columns: Optional[List[str]] = None
    feature_chunks: List[np.ndarray] = []

    for graph_csv in sorted(graph_patient_dir.glob("*.csv")):
        raw_csv = raw_patient_dir / graph_csv.name
        if not raw_csv.exists():
            raise FileNotFoundError(f"Missing raw CSV for {graph_csv}.")

        raw_rows, raw_headers = load_csv_rows(raw_csv)
        graph_rows, graph_headers = load_csv_rows(graph_csv)

        if len(raw_rows) != len(graph_rows):
            raise ValueError(f"Row count mismatch: {raw_csv} vs {graph_csv}")
        if len(raw_rows) == 0:
            continue

        if raw_fieldnames is None:
            raw_fieldnames = raw_headers
        if subtree_columns is None:
            subtree_columns = extract_subtree_columns(graph_headers, feature_prefix)
            graph_extra_columns = [
                column
                for column in graph_headers
                if column == "graph_degree" or column.startswith("subtree_size_h")
            ]

        coords = np.asarray(
            [[safe_float(row.get("x")), safe_float(row.get("y"))] for row in graph_rows],
            dtype=np.float32,
        )
        adjacency_lists = build_symmetric_knn_adjacency(coords, num_neighbors=num_neighbors)

        patch_cache[graph_csv.name] = {
            "raw_rows": raw_rows,
            "graph_rows": graph_rows,
            "adjacency_lists": adjacency_lists,
        }

        patch_matrix = np.asarray(
            [
                [safe_float(graph_row.get(column)) for column in subtree_columns]
                for graph_row in graph_rows
            ],
            dtype=np.float32,
        )
        feature_chunks.append(patch_matrix)

        for row_index, (raw_row, graph_row) in enumerate(zip(raw_rows, graph_rows)):
            raw_cell_id = raw_row.get("cell_id", "")
            graph_cell_id = graph_row.get("cell_id", "")
            if raw_cell_id and graph_cell_id and raw_cell_id != graph_cell_id:
                raise ValueError(
                    f"cell_id mismatch at {graph_csv.name} row {row_index}: "
                    f"{raw_cell_id} != {graph_cell_id}"
                )
            entries.append(
                {
                    "patient_id": patient_id,
                    "patch_csv": graph_csv.name,
                    "row_index": row_index,
                }
            )

    if raw_fieldnames is None or subtree_columns is None or graph_extra_columns is None:
        raise ValueError(f"No valid patch CSVs found for patient {patient_id}.")

    if feature_chunks:
        features = np.vstack(feature_chunks).astype(np.float32)
    else:
        features = np.zeros((0, len(subtree_columns)), dtype=np.float32)

    return entries, patch_cache, raw_fieldnames, subtree_columns, graph_extra_columns, features


def initialize_kmeans_pp(features: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    num_samples = features.shape[0]
    centers = np.empty((k, features.shape[1]), dtype=np.float32)
    first_index = int(rng.integers(num_samples))
    centers[0] = features[first_index]

    closest_sq = np.sum((features - centers[0]) ** 2, axis=1, dtype=np.float32)
    for center_index in range(1, k):
        total = float(np.sum(closest_sq))
        if total <= 0:
            sample_index = int(rng.integers(num_samples))
        else:
            probs = closest_sq / total
            sample_index = int(rng.choice(num_samples, p=probs))
        centers[center_index] = features[sample_index]
        new_sq = np.sum((features - centers[center_index]) ** 2, axis=1, dtype=np.float32)
        closest_sq = np.minimum(closest_sq, new_sq)
    return centers


def prepare_init_sample(
    features: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    num_samples = features.shape[0]
    if num_samples <= max_points:
        return features
    indices = rng.choice(num_samples, size=max_points, replace=False)
    return features[indices]


def assign_clusters_batched(
    features: np.ndarray,
    centers: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    labels = np.empty(features.shape[0], dtype=np.int32)
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        batch = features[start:end]
        squared = np.sum((batch[:, None, :] - centers[None, :, :]) ** 2, axis=2, dtype=np.float32)
        labels[start:end] = np.argmin(squared, axis=1)
    return labels


def recompute_centers(
    features: np.ndarray,
    labels: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    centers = np.empty((k, features.shape[1]), dtype=np.float32)
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    for cluster_id in range(k):
        if counts[cluster_id] == 0:
            centers[cluster_id] = features[int(rng.integers(features.shape[0]))]
            continue
        members = features[labels == cluster_id]
        centers[cluster_id] = np.mean(members, axis=0, dtype=np.float32)
    return centers


def run_kmeans(
    features: np.ndarray,
    k: int,
    seed: int,
    max_iter: int,
    batch_size: int,
    init_sample_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    init_sample = prepare_init_sample(features, max_points=init_sample_size, rng=rng)
    centers = initialize_kmeans_pp(init_sample, k, rng)
    labels = np.full(features.shape[0], -1, dtype=np.int32)

    for _ in range(max_iter):
        new_labels = assign_clusters_batched(features, centers, batch_size=batch_size)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        centers = recompute_centers(features, labels, k=k, rng=rng)

    return labels, centers


def find_medoid_index(
    cluster_features: np.ndarray,
    cluster_global_indices: np.ndarray,
    centroid: np.ndarray,
) -> int:
    squared = np.sum((cluster_features - centroid[None, :]) ** 2, axis=1, dtype=np.float32)
    best_local = int(np.argmin(squared))
    return int(cluster_global_indices[best_local])


def output_fieldnames(
    raw_fieldnames: Sequence[str],
    subtree_columns: Sequence[str],
    graph_extra_columns: Sequence[str],
) -> List[str]:
    fieldnames = [
        "selected_cluster_id",
        "cluster_scope",
        "cluster_size_within_patient",
        "medoid_patch_csv",
        "medoid_cell_id",
        "medoid_row_index",
        "member_patch_csv",
        "member_row_index",
        "hop_distance_from_medoid",
        "is_medoid_root",
    ]
    fieldnames.extend(f"raw_{column}" for column in raw_fieldnames)
    fieldnames.extend(subtree_columns)
    fieldnames.extend(graph_extra_columns)
    return fieldnames


def write_subgraph_csv(
    output_csv: Path,
    raw_fieldnames: Sequence[str],
    subtree_columns: Sequence[str],
    graph_extra_columns: Sequence[str],
    raw_rows: Sequence[Dict[str, str]],
    graph_rows: Sequence[Dict[str, str]],
    member_indices: Sequence[int],
    hop_distance: Dict[int, int],
    medoid_patch_csv: str,
    medoid_row_index: int,
    cluster_id: int,
    cluster_size: int,
    cluster_scope: str,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = output_fieldnames(raw_fieldnames, subtree_columns, graph_extra_columns)

    medoid_cell_id = raw_rows[medoid_row_index].get("cell_id", str(medoid_row_index))
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for member_index in member_indices:
            row = {
                "selected_cluster_id": cluster_id,
                "cluster_scope": cluster_scope,
                "cluster_size_within_patient": cluster_size,
                "medoid_patch_csv": medoid_patch_csv,
                "medoid_cell_id": medoid_cell_id,
                "medoid_row_index": medoid_row_index,
                "member_patch_csv": medoid_patch_csv,
                "member_row_index": member_index,
                "hop_distance_from_medoid": hop_distance[member_index],
                "is_medoid_root": int(member_index == medoid_row_index),
            }
            for column in raw_fieldnames:
                row[f"raw_{column}"] = raw_rows[member_index].get(column, "")
            for column in subtree_columns:
                row[column] = graph_rows[member_index].get(column, "")
            for column in graph_extra_columns:
                row[column] = graph_rows[member_index].get(column, "")
            writer.writerow(row)


def cleanup_patient_outputs(patient_output_dir: Path) -> None:
    if not patient_output_dir.exists():
        return
    for stale_csv in patient_output_dir.glob("*.csv"):
        stale_csv.unlink()


def process_patient_local(
    raw_root: Path,
    graph_root: Path,
    output_root: Path,
    patient_id: str,
    feature_prefix: str,
    depth_h: int,
    k: int,
    num_neighbors: int,
    seed: int,
    overwrite: bool,
    batch_size: int,
    init_sample_size: int,
    max_iter: int,
) -> Dict[str, object]:
    patient_output_dir = output_root / patient_id
    metadata_path = patient_output_dir / "selection_metadata.json"
    if metadata_path.exists() and not overwrite:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        metadata["skipped"] = True
        return metadata

    entries, patch_cache, raw_fieldnames, subtree_columns, graph_extra_columns, features = gather_patient_bundle(
        raw_root=raw_root,
        graph_root=graph_root,
        patient_id=patient_id,
        feature_prefix=feature_prefix,
        num_neighbors=num_neighbors,
    )
    if features.shape[0] == 0:
        raise ValueError(f"No entries found for patient {patient_id}.")

    k_eff = min(int(k), features.shape[0])
    labels, centers = run_kmeans(
        features,
        k=k_eff,
        seed=seed,
        max_iter=max_iter,
        batch_size=batch_size,
        init_sample_size=init_sample_size,
    )

    cluster_records: List[Dict[str, object]] = []
    for cluster_id in range(k_eff):
        member_indices = np.flatnonzero(labels == cluster_id).astype(np.int32)
        cluster_features = features[member_indices]
        medoid_global_index = find_medoid_index(cluster_features, member_indices, centers[cluster_id])
        medoid_entry = entries[medoid_global_index]
        cluster_records.append(
            {
                "cluster_id": int(cluster_id),
                "cluster_size": int(len(member_indices)),
                "medoid_patch_csv": str(medoid_entry["patch_csv"]),
                "medoid_row_index": int(medoid_entry["row_index"]),
            }
        )

    cluster_records.sort(key=lambda record: (-int(record["cluster_size"]), int(record["cluster_id"])))
    patient_output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        cleanup_patient_outputs(patient_output_dir)

    saved_subgraphs: List[Dict[str, object]] = []
    for save_rank, record in enumerate(cluster_records, start=1):
        patch_name = str(record["medoid_patch_csv"])
        patch_bundle = patch_cache[patch_name]
        medoid_row_index = int(record["medoid_row_index"])
        member_indices, hop_distance = bfs_subgraph(
            patch_bundle["adjacency_lists"], root_index=medoid_row_index, depth_h=depth_h
        )
        output_csv = patient_output_dir / f"Subgraph{save_rank}.csv"
        write_subgraph_csv(
            output_csv=output_csv,
            raw_fieldnames=raw_fieldnames,
            subtree_columns=subtree_columns,
            graph_extra_columns=graph_extra_columns,
            raw_rows=patch_bundle["raw_rows"],
            graph_rows=patch_bundle["graph_rows"],
            member_indices=member_indices,
            hop_distance=hop_distance,
            medoid_patch_csv=patch_name,
            medoid_row_index=medoid_row_index,
            cluster_id=int(record["cluster_id"]),
            cluster_size=int(record["cluster_size"]),
            cluster_scope="patient",
        )
        saved_subgraphs.append(
            {
                "subgraph_file": output_csv.name,
                "cluster_id": int(record["cluster_id"]),
                "cluster_size_within_patient": int(record["cluster_size"]),
                "medoid_patch_csv": patch_name,
                "medoid_row_index": medoid_row_index,
                "num_cells_in_subgraph": len(member_indices),
            }
        )

    metadata = {
        "patient_id": patient_id,
        "cluster_scope": "patient",
        "feature_prefix": feature_prefix,
        "depth_h": int(depth_h),
        "k_requested": int(k),
        "k_selected": int(k_eff),
        "num_root_subgraphs_clustered": int(features.shape[0]),
        "num_neighbors": int(num_neighbors),
        "subgraphs": saved_subgraphs,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def build_global_kmeans(
    graph_root: Path,
    patient_ids: Sequence[str],
    feature_prefix: str,
    k: int,
    seed: int,
    max_iter: int,
    batch_size: int,
    init_sample_size: int,
    progress_every: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    feature_chunks: List[np.ndarray] = []
    total_points = 0
    subtree_columns: Optional[List[str]] = None

    for patient_index, patient_id in enumerate(patient_ids, start=1):
        patient_features, patient_columns = load_patient_feature_matrix(
            graph_root=graph_root,
            patient_id=patient_id,
            feature_prefix=feature_prefix,
        )
        if subtree_columns is None:
            subtree_columns = patient_columns
        if patient_features.shape[0] > 0:
            feature_chunks.append(patient_features)
            total_points += int(patient_features.shape[0])

        if patient_index % max(1, int(progress_every)) == 0:
            print(
                json.dumps(
                    {
                        "event": "global_feature_load_progress",
                        "processed_patients": patient_index,
                        "loaded_root_subgraphs": total_points,
                    }
                )
            )

    if subtree_columns is None or not feature_chunks:
        raise ValueError("No graph features found for global k-means.")

    all_features = np.vstack(feature_chunks).astype(np.float32)
    k_eff = min(int(k), all_features.shape[0])
    labels, centers = run_kmeans(
        all_features,
        k=k_eff,
        seed=seed,
        max_iter=max_iter,
        batch_size=batch_size,
        init_sample_size=init_sample_size,
    )
    global_cluster_sizes = np.bincount(labels, minlength=k_eff).astype(np.int64)
    metadata = {
        "cluster_scope": "global",
        "feature_prefix": feature_prefix,
        "num_patients": len(patient_ids),
        "num_root_subgraphs_clustered": int(all_features.shape[0]),
        "k_requested": int(k),
        "k_selected": int(k_eff),
        "global_cluster_sizes": [int(value) for value in global_cluster_sizes.tolist()],
        "subtree_columns": subtree_columns,
    }
    return centers, labels, all_features, metadata


def process_patient_global(
    raw_root: Path,
    graph_root: Path,
    output_root: Path,
    patient_id: str,
    feature_prefix: str,
    depth_h: int,
    num_neighbors: int,
    centers: np.ndarray,
    global_cluster_sizes: Sequence[int],
    overwrite: bool,
    batch_size: int,
) -> Dict[str, object]:
    patient_output_dir = output_root / patient_id
    metadata_path = patient_output_dir / "selection_metadata.json"
    if metadata_path.exists() and not overwrite:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        metadata["skipped"] = True
        return metadata

    entries, patch_cache, raw_fieldnames, subtree_columns, graph_extra_columns, features = gather_patient_bundle(
        raw_root=raw_root,
        graph_root=graph_root,
        patient_id=patient_id,
        feature_prefix=feature_prefix,
        num_neighbors=num_neighbors,
    )
    if features.shape[0] == 0:
        raise ValueError(f"No entries found for patient {patient_id}.")

    labels = assign_clusters_batched(features, centers, batch_size=batch_size)

    patient_output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        cleanup_patient_outputs(patient_output_dir)

    saved_subgraphs: List[Dict[str, object]] = []
    num_clusters = int(centers.shape[0])
    for cluster_id in range(num_clusters):
        member_indices = np.flatnonzero(labels == cluster_id).astype(np.int32)
        if member_indices.size == 0:
            continue

        cluster_features = features[member_indices]
        medoid_global_index = find_medoid_index(cluster_features, member_indices, centers[cluster_id])
        medoid_entry = entries[medoid_global_index]
        patch_name = str(medoid_entry["patch_csv"])
        medoid_row_index = int(medoid_entry["row_index"])
        patch_bundle = patch_cache[patch_name]

        subgraph_member_indices, hop_distance = bfs_subgraph(
            patch_bundle["adjacency_lists"], root_index=medoid_row_index, depth_h=depth_h
        )
        output_csv = patient_output_dir / f"Subgraph_cluster{cluster_id + 1:03d}.csv"
        write_subgraph_csv(
            output_csv=output_csv,
            raw_fieldnames=raw_fieldnames,
            subtree_columns=subtree_columns,
            graph_extra_columns=graph_extra_columns,
            raw_rows=patch_bundle["raw_rows"],
            graph_rows=patch_bundle["graph_rows"],
            member_indices=subgraph_member_indices,
            hop_distance=hop_distance,
            medoid_patch_csv=patch_name,
            medoid_row_index=medoid_row_index,
            cluster_id=cluster_id,
            cluster_size=int(member_indices.size),
            cluster_scope="global",
        )
        saved_subgraphs.append(
            {
                "subgraph_file": output_csv.name,
                "cluster_id": cluster_id,
                "cluster_size_within_patient": int(member_indices.size),
                "cluster_size_all_patients": int(global_cluster_sizes[cluster_id]),
                "medoid_patch_csv": patch_name,
                "medoid_row_index": medoid_row_index,
                "num_cells_in_subgraph": len(subgraph_member_indices),
            }
        )

    metadata = {
        "patient_id": patient_id,
        "cluster_scope": "global",
        "feature_prefix": feature_prefix,
        "depth_h": int(depth_h),
        "k_selected": int(centers.shape[0]),
        "num_root_subgraphs_in_patient": int(features.shape[0]),
        "num_neighbors": int(num_neighbors),
        "subgraphs": saved_subgraphs,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def run_patient_mode(args: argparse.Namespace, patient_ids: Sequence[str], depth_h: int) -> None:
    raw_root = Path(args.raw_root)
    graph_root = Path(args.graph_root)
    output_root = Path(args.output_root)
    processed = 0
    skipped = 0

    for patient_id in patient_ids:
        metadata = process_patient_local(
            raw_root=raw_root,
            graph_root=graph_root,
            output_root=output_root,
            patient_id=patient_id,
            feature_prefix=args.feature_prefix,
            depth_h=depth_h,
            k=args.k,
            num_neighbors=args.num_neighbors,
            seed=args.seed,
            overwrite=args.overwrite,
            batch_size=args.kmeans_batch_size,
            init_sample_size=args.kmeans_init_sample,
            max_iter=args.kmeans_max_iter,
        )
        processed += 1
        if metadata.get("skipped"):
            skipped += 1
        if processed % max(1, int(args.progress_every)) == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "cluster_scope": "patient",
                        "processed_patients": processed,
                        "skipped_patients": skipped,
                        "last_patient_id": patient_id,
                    }
                )
            )

    print(
        json.dumps(
            {
                "event": "finished",
                "cluster_scope": "patient",
                "processed_patients": processed,
                "skipped_patients": skipped,
                "output_root": str(output_root),
                "k": int(args.k),
                "depth_h": int(depth_h),
            }
        )
    )


def run_global_mode(args: argparse.Namespace, patient_ids: Sequence[str], depth_h: int) -> None:
    raw_root = Path(args.raw_root)
    graph_root = Path(args.graph_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    centers, labels, all_features, global_metadata = build_global_kmeans(
        graph_root=graph_root,
        patient_ids=patient_ids,
        feature_prefix=args.feature_prefix,
        k=args.k,
        seed=args.seed,
        max_iter=args.kmeans_max_iter,
        batch_size=args.kmeans_batch_size,
        init_sample_size=args.kmeans_init_sample,
        progress_every=args.progress_every,
    )
    del labels
    del all_features

    global_metadata.update(
        {
            "depth_h": int(depth_h),
            "num_neighbors": int(args.num_neighbors),
            "seed": int(args.seed),
            "kmeans_max_iter": int(args.kmeans_max_iter),
            "kmeans_batch_size": int(args.kmeans_batch_size),
            "kmeans_init_sample": int(args.kmeans_init_sample),
        }
    )
    with (output_root / GLOBAL_METADATA_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(global_metadata, handle, indent=2)

    processed = 0
    skipped = 0
    for patient_id in patient_ids:
        metadata = process_patient_global(
            raw_root=raw_root,
            graph_root=graph_root,
            output_root=output_root,
            patient_id=patient_id,
            feature_prefix=args.feature_prefix,
            depth_h=depth_h,
            num_neighbors=args.num_neighbors,
            centers=centers,
            global_cluster_sizes=global_metadata["global_cluster_sizes"],
            overwrite=args.overwrite,
            batch_size=args.kmeans_batch_size,
        )
        processed += 1
        if metadata.get("skipped"):
            skipped += 1
        if processed % max(1, int(args.progress_every)) == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "cluster_scope": "global",
                        "processed_patients": processed,
                        "skipped_patients": skipped,
                        "last_patient_id": patient_id,
                    }
                )
            )

    print(
        json.dumps(
            {
                "event": "finished",
                "cluster_scope": "global",
                "processed_patients": processed,
                "skipped_patients": skipped,
                "output_root": str(output_root),
                "k": int(args.k),
                "depth_h": int(depth_h),
            }
        )
    )


def main() -> None:
    args = parse_args()
    graph_root = Path(args.graph_root)
    patient_ids = iter_patient_ids(graph_root, args.max_patients)
    depth_h = args.depth_h if args.depth_h is not None else parse_depth_from_prefix(args.feature_prefix)

    if args.cluster_scope == "patient":
        run_patient_mode(args, patient_ids, depth_h)
    else:
        run_global_mode(args, patient_ids, depth_h)


if __name__ == "__main__":
    main()
