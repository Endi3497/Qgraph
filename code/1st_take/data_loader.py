import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import DataConfig

try:
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - optional outside quantum_env
    Dataset = object


PATCH_COORDINATE_PATTERN = re.compile(r"_x(?P<x>\d+)_y(?P<y>\d+)$")


@dataclass
class GraphNode:
    features: List[float]
    coord: Tuple[float, float]
    node_id: str


@dataclass
class PatchSample:
    slide_id: str
    patch_name: str
    patch_coord: Tuple[float, float]
    cells: List[GraphNode]


@dataclass
class SlideSample:
    slide_id: str
    label: int
    split: str
    patches: List[PatchSample]


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clip01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value

def parse_patch_coordinate(patch_stem: str) -> Tuple[float, float]:
    match = PATCH_COORDINATE_PATTERN.search(patch_stem)
    if match is None:
        return (0.0, 0.0)
    return (float(match.group("x")), float(match.group("y")))


def build_feature_vector(row: Dict[str, str]) -> List[float]:
    # The normalized CSV is expected to already contain bounded features in [0, 1].
    return [
        clip01(safe_float(row.get("cell_type"))),
        clip01(safe_float(row.get("area"))),
        clip01(safe_float(row.get("aspect"))),
        clip01(safe_float(row.get("CV"))),
        clip01(safe_float(row.get("entropy"))),
        clip01(safe_float(row.get("clump_count"))),
        clip01(safe_float(row.get("clump_density"))),
        clip01(safe_float(row.get("clump_dominance"))),
    ]


def load_split_rows(data_config: DataConfig, split: Optional[str] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(data_config.split_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split is not None and row["split"] != split:
                continue
            rows.append(row)
    return rows


def load_patch(patch_csv: Path, slide_id: str, max_cells_per_patch: Optional[int] = None) -> PatchSample:
    cells: List[GraphNode] = []
    with open(patch_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            if max_cells_per_patch is not None and row_index >= max_cells_per_patch:
                break
            cells.append(
                GraphNode(
                    features=build_feature_vector(row),
                    coord=(safe_float(row.get("x")), safe_float(row.get("y"))),
                    node_id=f"{patch_csv.stem}:cell:{row.get('cell_id', row_index)}",
                )
            )
    return PatchSample(
        slide_id=slide_id,
        patch_name=patch_csv.stem,
        patch_coord=parse_patch_coordinate(patch_csv.stem),
        cells=cells,
    )


def load_slide_sample(row: Dict[str, str], data_config: DataConfig) -> SlideSample:
    slide_id = row["slide_id"]
    slide_dir = Path(data_config.normalized_root) / slide_id
    patch_files = sorted(slide_dir.glob("*.csv"))
    if data_config.max_patches_per_slide is not None:
        patch_files = patch_files[: data_config.max_patches_per_slide]

    patches = [
        load_patch(
            patch_csv=patch_csv,
            slide_id=slide_id,
            max_cells_per_patch=data_config.max_cells_per_patch,
        )
        for patch_csv in patch_files
    ]

    return SlideSample(
        slide_id=slide_id,
        label=int(row["label"]),
        split=row["split"],
        patches=patches,
    )


def iter_slide_samples(
    data_config: DataConfig,
    split: Optional[str] = None,
    max_slides: Optional[int] = None,
) -> Iterable[SlideSample]:
    rows = load_split_rows(data_config, split=split)
    if max_slides is not None:
        rows = rows[:max_slides]
    for row in rows:
        yield load_slide_sample(row, data_config)


class SlideGraphDataset(Dataset):
    def __init__(
        self,
        data_config: DataConfig,
        split: str,
        max_slides: Optional[int] = None,
    ):
        self.data_config = data_config
        self.rows = load_split_rows(data_config, split=split)
        if max_slides is not None:
            self.rows = self.rows[:max_slides]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SlideSample:
        return load_slide_sample(self.rows[index], self.data_config)


def collate_slide_samples(batch: Sequence[SlideSample]) -> List[SlideSample]:
    return list(batch)
