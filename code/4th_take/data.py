import csv
import math
import re
from dataclasses import dataclass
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
DEFAULT_SELECTED_ROOT = "/home/jy6923/Qgraph/results/4th/kmeans_all_patient"
FEATURE_DEPTH_PATTERN = re.compile(r"subtree_h(?P<depth>\d+)_")
SUBGRAPH_CLUSTER_PATTERN = re.compile(r"Subgraph_cluster(?P<cluster_id>\d+)\.csv$")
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
    subgraph_features: torch.Tensor
    subgraph_coords: torch.Tensor
    cluster_ids: List[int]
    subgraph_files: List[str]


def safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        return float(value)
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
        return 10**9
    return int(match.group("cluster_id"))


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

    features = [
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
    return features


def normalize_subgraph_feature_vector(
    row: Dict[str, str],
    feature_prefix: str,
    feature_depth: int,
) -> List[float]:
    scale = float(2 ** feature_depth)
    columns = expected_subtree_columns(feature_prefix)
    return [clamp01(safe_float(row.get(column)) / scale) for column in columns]


def find_medoid_root_row(csv_path: Path) -> Dict[str, str]:
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fallback_row: Optional[Dict[str, str]] = None
        for row in reader:
            row = dict(row)
            if fallback_row is None:
                fallback_row = row
            if row.get("is_medoid_root") == "1":
                return row
    if fallback_row is None:
        raise ValueError(f"No rows found in {csv_path}")
    return fallback_row


def load_subgraph_descriptor(
    subgraph_csv: Path,
    feature_source: str,
    feature_prefix: str,
    feature_depth: int,
) -> Tuple[List[float], Tuple[float, float], int, str]:
    root_row = find_medoid_root_row(subgraph_csv)

    if feature_source == "raw":
        feature_vector = normalize_raw_feature_vector(root_row)
    else:
        feature_vector = normalize_subgraph_feature_vector(root_row, feature_prefix, feature_depth)

    patch_name = root_row.get("raw_patch_name") or root_row.get("member_patch_csv") or ""
    origin_x, origin_y = parse_patch_origin(patch_name)
    global_x = origin_x + safe_float(root_row.get("raw_x"))
    global_y = origin_y + safe_float(root_row.get("raw_y"))
    cluster_id = parse_cluster_id_from_filename(subgraph_csv)
    return feature_vector, (global_x, global_y), cluster_id, subgraph_csv.name


def load_slide_subgraphs(
    split_row: Dict[str, str],
    selected_root: str,
    feature_source: str,
    feature_prefix: str,
    max_subgraphs: Optional[int] = 16,
) -> SlideSubgraphSample:
    slide_id = split_row["slide_id"]
    slide_dir = Path(selected_root) / slide_id
    if not slide_dir.is_dir():
        raise FileNotFoundError(f"Selected-subgraph directory not found: {slide_dir}")

    subgraph_files = sorted(slide_dir.glob("Subgraph_cluster*.csv"), key=parse_cluster_id_from_filename)
    if max_subgraphs is not None:
        subgraph_files = subgraph_files[:max_subgraphs]

    feature_depth = parse_feature_depth(feature_prefix)
    features: List[List[float]] = []
    coords: List[List[float]] = []
    cluster_ids: List[int] = []
    filenames: List[str] = []

    for subgraph_csv in subgraph_files:
        feature_vector, (global_x, global_y), cluster_id, filename = load_subgraph_descriptor(
            subgraph_csv=subgraph_csv,
            feature_source=feature_source,
            feature_prefix=feature_prefix,
            feature_depth=feature_depth,
        )
        features.append(feature_vector)
        coords.append([global_x, global_y])
        cluster_ids.append(cluster_id)
        filenames.append(filename)

    if not features:
        raise ValueError(f"No selected subgraphs found for slide {slide_id} under {slide_dir}")

    return SlideSubgraphSample(
        slide_id=slide_id,
        patient_id=split_row["patient_id"],
        split=split_row["split"],
        label=int(split_row["label"]),
        subgraph_features=torch.tensor(features, dtype=torch.float32),
        subgraph_coords=torch.tensor(coords, dtype=torch.float32),
        cluster_ids=cluster_ids,
        subgraph_files=filenames,
    )


class SelectedSubgraphDataset(Dataset):
    def __init__(
        self,
        split_csv: str = DEFAULT_SPLIT_CSV,
        selected_root: str = DEFAULT_SELECTED_ROOT,
        feature_source: str = "subgraph",
        feature_prefix: str = "subtree_h2_",
        split: Optional[str] = None,
        max_slides: Optional[int] = None,
        max_subgraphs: Optional[int] = 16,
    ):
        self.split_csv = split_csv
        self.selected_root = selected_root
        self.feature_source = feature_source
        self.feature_prefix = feature_prefix
        self.max_subgraphs = max_subgraphs
        self.rows = load_split_rows(split_csv, split=split)
        if max_slides is not None:
            self.rows = self.rows[:max_slides]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SlideSubgraphSample:
        return load_slide_subgraphs(
            split_row=self.rows[index],
            selected_root=self.selected_root,
            feature_source=self.feature_source,
            feature_prefix=self.feature_prefix,
            max_subgraphs=self.max_subgraphs,
        )


def class_count_summary(dataset: SelectedSubgraphDataset) -> Dict[str, int]:
    counts = {"0": 0, "1": 0}
    for row in dataset.rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    return counts


def collate_selected_subgraphs(batch: Sequence[SlideSubgraphSample]) -> List[SlideSubgraphSample]:
    return list(batch)
