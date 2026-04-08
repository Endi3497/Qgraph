import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset


GRAPH_FEATURE_COLUMNS: Tuple[str, ...] = (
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
DEFAULT_FEATURE_ROOT = "/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch"
FEATURE_DEPTH_PATTERN = re.compile(r"subtree_h(?P<depth>\d+)_")


@dataclass
class PatientRowsSample:
    slide_id: str
    patient_id: str
    split: str
    label: int
    rows: torch.Tensor


def safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_feature_depth(feature_prefix: str) -> int:
    match = FEATURE_DEPTH_PATTERN.search(feature_prefix)
    if match is None:
        raise ValueError(
            f"Could not infer subtree depth from feature prefix '{feature_prefix}'. "
            "Expected something like 'subtree_h2_'."
        )
    return int(match.group("depth"))


def normalize_subtree_features(rows_tensor: torch.Tensor, feature_depth: int) -> torch.Tensor:
    if rows_tensor.numel() == 0:
        return rows_tensor
    scale = float(2 ** feature_depth)
    normalized = rows_tensor / scale
    return torch.clamp(normalized, min=0.0, max=1.0)


def load_split_rows(split_csv: str, split: Optional[str] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(split_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split is not None and row["split"] != split:
                continue
            rows.append(dict(row))
    return rows


def expected_feature_columns(feature_prefix: str) -> Tuple[str, ...]:
    return tuple(f"{feature_prefix}{column}" for column in GRAPH_FEATURE_COLUMNS)


def load_patient_rows(
    split_row: Dict[str, str],
    feature_root: str,
    feature_prefix: str,
    max_patches_per_slide: Optional[int] = None,
    max_rows_per_patient: Optional[int] = None,
) -> PatientRowsSample:
    slide_id = split_row["slide_id"]
    slide_dir = Path(feature_root) / slide_id
    if not slide_dir.is_dir():
        raise FileNotFoundError(f"Slide directory not found: {slide_dir}")

    patch_files = sorted(slide_dir.glob("*.csv"))
    if max_patches_per_slide is not None:
        patch_files = patch_files[:max_patches_per_slide]

    feature_columns = expected_feature_columns(feature_prefix)
    feature_depth = parse_feature_depth(feature_prefix)
    collected_rows: List[List[float]] = []

    for patch_csv in patch_files:
        with open(patch_csv, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            missing = [column for column in feature_columns if column not in reader.fieldnames]
            if missing:
                raise KeyError(
                    f"Missing expected feature columns in {patch_csv}: {missing}. "
                    f"Expected prefix '{feature_prefix}'."
                )

            for row in reader:
                collected_rows.append([safe_float(row[column]) for column in feature_columns])
                if max_rows_per_patient is not None and len(collected_rows) >= max_rows_per_patient:
                    break
        if max_rows_per_patient is not None and len(collected_rows) >= max_rows_per_patient:
            break

    if collected_rows:
        rows_tensor = torch.tensor(collected_rows, dtype=torch.float32)
    else:
        rows_tensor = torch.empty((0, len(feature_columns)), dtype=torch.float32)
    rows_tensor = normalize_subtree_features(rows_tensor, feature_depth)

    return PatientRowsSample(
        slide_id=slide_id,
        patient_id=split_row["patient_id"],
        split=split_row["split"],
        label=int(split_row["label"]),
        rows=rows_tensor,
    )


class PatientRowsDataset(Dataset):
    def __init__(
        self,
        split_csv: str = DEFAULT_SPLIT_CSV,
        feature_root: str = DEFAULT_FEATURE_ROOT,
        feature_prefix: str = "subtree_h2_",
        split: Optional[str] = None,
        max_slides: Optional[int] = None,
        max_patches_per_slide: Optional[int] = None,
        max_rows_per_patient: Optional[int] = None,
    ):
        self.split_csv = split_csv
        self.feature_root = feature_root
        self.feature_prefix = feature_prefix
        self.max_patches_per_slide = max_patches_per_slide
        self.max_rows_per_patient = max_rows_per_patient
        self.rows = load_split_rows(split_csv, split=split)
        if max_slides is not None:
            self.rows = self.rows[:max_slides]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> PatientRowsSample:
        return load_patient_rows(
            split_row=self.rows[index],
            feature_root=self.feature_root,
            feature_prefix=self.feature_prefix,
            max_patches_per_slide=self.max_patches_per_slide,
            max_rows_per_patient=self.max_rows_per_patient,
        )


def collate_patient_rows(batch: Sequence[PatientRowsSample]) -> List[PatientRowsSample]:
    return list(batch)
