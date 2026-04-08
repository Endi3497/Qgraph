import csv
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset


RAW_FEATURE_COLUMNS: Tuple[str, ...] = (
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

DEFAULT_SPLIT_CSV = (
    "/home/jy6923/Qgraph/label/breast/internal/taskG/Profiled ER/Profiled ER_split_5fold_fold0.csv"
)
DEFAULT_SELECTED_ROOT = "/home/jy6923/Qgraph/results/4th/kmeans_all_patient_100"
DEFAULT_GRAPH_ROOT = "/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch"
FEATURE_DEPTH_PATTERN = re.compile(r"subtree_h(?P<depth>\d+)_")
SUBGRAPH_CLUSTER_PATTERN = re.compile(r"Subgraph_cluster(?P<cluster_id>\d+)\.csv$")
SUBGRAPH_LOCAL_PATTERN = re.compile(r"Subgraph(?P<cluster_id>\d+)\.csv$")
PATCH_COORD_PATTERN = re.compile(r"_x(?P<x>\d+)_y(?P<y>\d+)")

CELL_TYPE_MAP: Dict[str, float] = {
    "Connective": 0.2,
    "Dead": 0.4,
    "Epithelial": 0.6,
    "Inflammatory": 0.8,
    "Neoplastic": 1.0,
}


@dataclass
class SlideSubgraphSample:
    slide_id: str
    patient_id: str
    split: str
    label: int
    subgraph_features: List[torch.Tensor]
    subgraph_coords: List[torch.Tensor]
    subgraph_edge_indices: List[torch.Tensor]
    cluster_ids: List[int]
    subgraph_files: List[str]


def safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Optional[str], default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_feature_depth(feature_prefix: str) -> int:
    match = FEATURE_DEPTH_PATTERN.search(feature_prefix)
    if match is None:
        raise ValueError(
            f"Could not infer subtree depth from feature prefix '{feature_prefix}'. "
            "Expected something like 'subtree_h2_'."
        )
    return int(match.group("depth"))


def parse_cluster_id_from_filename(path: Path) -> int:
    match = SUBGRAPH_CLUSTER_PATTERN.search(path.name)
    if match is None:
        match = SUBGRAPH_LOCAL_PATTERN.search(path.name)
    if match is None:
        return 10**9
    return int(match.group("cluster_id"))


def list_subgraph_csvs(slide_dir: Path) -> List[Path]:
    files = sorted(slide_dir.glob("Subgraph_cluster*.csv"), key=parse_cluster_id_from_filename)
    if files:
        return files
    return sorted(slide_dir.glob("Subgraph*.csv"), key=parse_cluster_id_from_filename)


def parse_patch_origin(patch_name: str) -> Tuple[float, float]:
    stem = patch_name
    if stem.endswith(".png"):
        stem = stem[:-4]
    if stem.endswith(".csv"):
        stem = stem[:-4]
    match = PATCH_COORD_PATTERN.search(stem)
    if match is None:
        return 0.0, 0.0
    return float(match.group("x")), float(match.group("y"))


def pairwise_distances(coords: torch.Tensor) -> torch.Tensor:
    diffs = coords[:, None, :] - coords[None, :, :]
    squared = torch.sum(diffs * diffs, dim=-1)
    return torch.sqrt(torch.clamp(squared, min=0.0))


@lru_cache(maxsize=4096)
def load_patch_adjacency(
    graph_root: str,
    slide_id: str,
    patch_csv_name: str,
    num_neighbors: int,
) -> torch.Tensor:
    patch_path = Path(graph_root) / slide_id / patch_csv_name
    rows: List[Dict[str, str]] = []
    with patch_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))

    if not rows:
        return torch.zeros((0, 0), dtype=torch.bool)

    coords = torch.tensor(
        [[safe_float(row.get("x")), safe_float(row.get("y"))] for row in rows],
        dtype=torch.float32,
    )
    num_nodes = int(coords.shape[0])
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.bool)
    if num_nodes <= 1:
        return adjacency

    k = max(1, min(int(num_neighbors), num_nodes - 1))
    distances = pairwise_distances(coords)
    order = torch.argsort(distances, dim=1)
    neighbor_index = order[:, 1 : k + 1]

    for i in range(num_nodes):
        for j in neighbor_index[i].tolist():
            adjacency[i, j] = True
            adjacency[j, i] = True

    return adjacency


def load_split_rows(split_csv: str, split: Optional[str] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(split_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split is not None and row["split"] != split:
                continue
            rows.append(dict(row))
    return rows


def expected_subtree_columns(feature_prefix: str) -> Tuple[str, ...]:
    return tuple(f"{feature_prefix}{column}" for column in RAW_FEATURE_COLUMNS)


def normalize_raw_feature_vector(row: Dict[str, str]) -> List[float]:
    area = max(safe_float(row.get("raw_area")), 0.0)
    aspect = max(safe_float(row.get("raw_aspect"), 1.0), 1.0)
    cv = max(safe_float(row.get("raw_CV")), 0.0)
    entropy = safe_float(row.get("raw_entropy"))
    clump_count = max(safe_float(row.get("raw_clump_count")), 0.0)
    clump_density = max(safe_float(row.get("raw_clump_density")), 0.0)
    clump_dominance = safe_float(row.get("raw_clump_dominance"))
    denom = max(1.0, math.floor(area / 5.0))

    cell_type_raw = row.get("raw_cell_type", "")
    cell_type = CELL_TYPE_MAP.get(cell_type_raw, clamp01(safe_float(cell_type_raw)))

    return [
        clamp01(cell_type),
        clamp01(math.log1p(area) / (1.0 + math.log1p(area))),
        clamp01(safe_float(row.get("raw_ecc"))),
        clamp01(safe_float(row.get("raw_solidity"))),
        clamp01(1.0 - 1.0 / aspect),
        clamp01(entropy / 8.0),
        clamp01(cv / (1.0 + cv)),
        clamp01(clump_count / denom),
        clamp01(clump_density / 0.2),
        clamp01(clump_dominance),
    ]


def normalize_subgraph_feature_vector(
    row: Dict[str, str],
    feature_prefix: str,
    feature_depth: int,
) -> List[float]:
    scale = float(2**feature_depth)
    columns = expected_subtree_columns(feature_prefix)
    return [clamp01(safe_float(row.get(column)) / scale) for column in columns]


def row_global_coord(row: Dict[str, str]) -> Tuple[float, float]:
    patch_name = row.get("raw_patch_name") or row.get("member_patch_csv") or ""
    origin_x, origin_y = parse_patch_origin(patch_name)
    global_x = origin_x + safe_float(row.get("raw_x"))
    global_y = origin_y + safe_float(row.get("raw_y"))
    return global_x, global_y


def rank_rows_for_truncation(rows: Sequence[Dict[str, str]]) -> List[int]:
    medoid_global = next((idx for idx, row in enumerate(rows) if row.get("is_medoid_root") == "1"), 0)
    medoid_x, medoid_y = row_global_coord(rows[medoid_global])

    def key_fn(index: int) -> Tuple[int, float, int]:
        row = rows[index]
        hop = safe_int(row.get("hop_distance_from_medoid"), default=99)
        x, y = row_global_coord(row)
        sq_dist = (x - medoid_x) ** 2 + (y - medoid_y) ** 2
        return hop, sq_dist, index

    return sorted(range(len(rows)), key=key_fn)


def load_subgraph_cells(
    subgraph_csv: Path,
    slide_id: str,
    graph_root: str,
    feature_source: str,
    feature_prefix: str,
    feature_depth: int,
    num_neighbors: int,
    max_cells_per_subgraph: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str]:
    rows: List[Dict[str, str]] = []
    with open(subgraph_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))

    if not rows:
        raise ValueError(f"No rows found in {subgraph_csv}")

    if max_cells_per_subgraph is not None and len(rows) > max_cells_per_subgraph:
        keep_indices = rank_rows_for_truncation(rows)[:max_cells_per_subgraph]
        rows = [rows[index] for index in keep_indices]

    feature_rows: List[List[float]] = []
    coord_rows: List[List[float]] = []
    member_row_indices: List[int] = []
    for row in rows:
        if feature_source == "raw":
            feature_vector = normalize_raw_feature_vector(row)
        else:
            feature_vector = normalize_subgraph_feature_vector(row, feature_prefix, feature_depth)
        global_x, global_y = row_global_coord(row)
        feature_rows.append(feature_vector)
        coord_rows.append([global_x, global_y])
        member_row_indices.append(safe_int(row.get("member_row_index"), default=-1))

    patch_csv_name = rows[0].get("member_patch_csv") or rows[0].get("medoid_patch_csv") or ""
    patch_adjacency = load_patch_adjacency(
        graph_root=graph_root,
        slide_id=slide_id,
        patch_csv_name=patch_csv_name,
        num_neighbors=num_neighbors,
    )
    index_lookup = {member_index: local_index for local_index, member_index in enumerate(member_row_indices)}
    edge_pairs: List[List[int]] = []
    for source_local, source_global in enumerate(member_row_indices):
        if source_global < 0 or source_global >= patch_adjacency.shape[0]:
            continue
        neighbors = torch.nonzero(patch_adjacency[source_global], as_tuple=False).flatten().tolist()
        for target_global in neighbors:
            target_local = index_lookup.get(int(target_global))
            if target_local is None or target_local <= source_local:
                continue
            edge_pairs.append([source_local, target_local])

    if not edge_pairs:
        if len(rows) == 1:
            edge_pairs = [[0, 0]]
        else:
            raise ValueError(f"No direct graph edges recovered for {subgraph_csv}")

    cluster_id = parse_cluster_id_from_filename(subgraph_csv)
    return (
        torch.tensor(feature_rows, dtype=torch.float32),
        torch.tensor(coord_rows, dtype=torch.float32),
        torch.tensor(edge_pairs, dtype=torch.long),
        cluster_id,
        subgraph_csv.name,
    )


def load_slide_subgraphs(
    split_row: Dict[str, str],
    selected_root: str,
    graph_root: str,
    feature_source: str,
    feature_prefix: str,
    max_subgraphs: Optional[int] = 16,
    num_neighbors: int = 30,
    max_cells_per_subgraph: Optional[int] = None,
) -> SlideSubgraphSample:
    slide_id = split_row["slide_id"]
    slide_dir = Path(selected_root) / slide_id
    if not slide_dir.is_dir():
        raise FileNotFoundError(f"Selected-subgraph directory not found: {slide_dir}")

    subgraph_files = list_subgraph_csvs(slide_dir)
    if max_subgraphs is not None:
        subgraph_files = subgraph_files[:max_subgraphs]

    feature_depth = parse_feature_depth(feature_prefix)
    subgraph_features: List[torch.Tensor] = []
    subgraph_coords: List[torch.Tensor] = []
    subgraph_edge_indices: List[torch.Tensor] = []
    cluster_ids: List[int] = []
    filenames: List[str] = []

    for subgraph_csv in subgraph_files:
        feature_matrix, coord_matrix, edge_index, cluster_id, filename = load_subgraph_cells(
            subgraph_csv=subgraph_csv,
            slide_id=slide_id,
            graph_root=graph_root,
            feature_source=feature_source,
            feature_prefix=feature_prefix,
            feature_depth=feature_depth,
            num_neighbors=num_neighbors,
            max_cells_per_subgraph=max_cells_per_subgraph,
        )
        subgraph_features.append(feature_matrix)
        subgraph_coords.append(coord_matrix)
        subgraph_edge_indices.append(edge_index)
        cluster_ids.append(cluster_id)
        filenames.append(filename)

    if not subgraph_features:
        raise ValueError(f"No selected subgraphs found for slide {slide_id} under {slide_dir}")

    return SlideSubgraphSample(
        slide_id=slide_id,
        patient_id=split_row["patient_id"],
        split=split_row["split"],
        label=int(split_row["label"]),
        subgraph_features=subgraph_features,
        subgraph_coords=subgraph_coords,
        subgraph_edge_indices=subgraph_edge_indices,
        cluster_ids=cluster_ids,
        subgraph_files=filenames,
    )


class SelectedSubgraphDataset(Dataset):
    def __init__(
        self,
        split_csv: str = DEFAULT_SPLIT_CSV,
        selected_root: str = DEFAULT_SELECTED_ROOT,
        graph_root: str = DEFAULT_GRAPH_ROOT,
        feature_source: str = "subgraph",
        feature_prefix: str = "subtree_h2_",
        split: Optional[str] = None,
        max_slides: Optional[int] = None,
        max_subgraphs: Optional[int] = 16,
        num_neighbors: int = 30,
        max_cells_per_subgraph: Optional[int] = None,
    ):
        self.split_csv = split_csv
        self.selected_root = selected_root
        self.graph_root = graph_root
        self.feature_source = feature_source
        self.feature_prefix = feature_prefix
        self.max_subgraphs = max_subgraphs
        self.num_neighbors = num_neighbors
        self.max_cells_per_subgraph = max_cells_per_subgraph
        self.rows = load_split_rows(split_csv, split=split)
        if max_slides is not None:
            self.rows = self.rows[:max_slides]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SlideSubgraphSample:
        return load_slide_subgraphs(
            split_row=self.rows[index],
            selected_root=self.selected_root,
            graph_root=self.graph_root,
            feature_source=self.feature_source,
            feature_prefix=self.feature_prefix,
            max_subgraphs=self.max_subgraphs,
            num_neighbors=self.num_neighbors,
            max_cells_per_subgraph=self.max_cells_per_subgraph,
        )


def class_count_summary(dataset: SelectedSubgraphDataset) -> Dict[str, int]:
    counts = {"0": 0, "1": 0}
    for row in dataset.rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    return counts


def collate_selected_subgraphs(batch: Sequence[SlideSubgraphSample]) -> List[SlideSubgraphSample]:
    return list(batch)
