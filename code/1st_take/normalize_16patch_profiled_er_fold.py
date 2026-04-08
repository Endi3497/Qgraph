#!/usr/bin/env python3

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


FIXED_CELL_TYPE_MAPPING = {
    "Connective": 0.2,
    "Dead": 0.4,
    "Epithelial": 0.6,
    "Inflammatory": 0.8,
    "Neoplastic": 1.0,
}

AREA_SIZE_KEY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("w", "h"),
    ("width", "height"),
    ("mask_w", "mask_h"),
    ("bbox_w", "bbox_h"),
)


def safe_float(value, default=0.0):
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


def bounded_log1p(value: float) -> float:
    transformed = math.log1p(max(value, 0.0))
    return transformed / (1.0 + transformed)


def infer_area_denominator(row: Dict[str, str]) -> Optional[float]:
    for width_key, height_key in AREA_SIZE_KEY_PAIRS:
        width = safe_float(row.get(width_key), default=-1.0)
        height = safe_float(row.get(height_key), default=-1.0)
        if width > 0.0 and height > 0.0:
            return width * height
    return None


def normalize_area(row: Dict[str, str]) -> Tuple[float, str]:
    raw_area = max(0.0, safe_float(row.get("area")))
    denominator = infer_area_denominator(row)
    if denominator is not None and denominator > 0.0:
        return clip01(raw_area / denominator), "area/(w*h)"
    return clip01(bounded_log1p(raw_area)), "log1p(area)/(1+log1p(area))"


def normalize_aspect(raw_aspect: float) -> float:
    aspect = max(raw_aspect, 1.0)
    return clip01(1.0 - (1.0 / aspect))


def normalize_cv(raw_cv: float) -> float:
    cv = max(raw_cv, 0.0)
    return clip01(cv / (1.0 + cv))


def normalize_clump_count(raw_clump_count: float, raw_area: float) -> float:
    count = max(raw_clump_count, 0.0)
    area = max(raw_area, 0.0)
    denominator = max(1, math.floor(area / 5.0))
    return clip01(count / float(denominator))


def collect_slide_dirs(raw_root: Path) -> List[Path]:
    return sorted(path for path in raw_root.iterdir() if path.is_dir())


def normalize_row(row: Dict[str, str], area_mode_counts: Dict[str, int]) -> Dict[str, str]:
    normalized = dict(row)
    normalized["x"] = f"{clip01(safe_float(row.get('x')) / 1024.0):.8f}"
    normalized["y"] = f"{clip01(safe_float(row.get('y')) / 1024.0):.8f}"

    cell_type = row.get("cell_type")
    if cell_type not in FIXED_CELL_TYPE_MAPPING:
        raise ValueError(f"Unknown cell_type '{cell_type}'")
    normalized["cell_type"] = f"{FIXED_CELL_TYPE_MAPPING[cell_type]:.8f}"

    area_raw = safe_float(row.get("area"))
    area_value, area_mode = normalize_area(row)
    area_mode_counts[area_mode] = area_mode_counts.get(area_mode, 0) + 1
    normalized["area"] = f"{area_value:.8f}"
    normalized["ecc"] = f"{clip01(safe_float(row.get('ecc'))):.8f}"
    normalized["solidity"] = f"{clip01(safe_float(row.get('solidity'))):.8f}"
    normalized["aspect"] = f"{normalize_aspect(safe_float(row.get('aspect'), 1.0)):.8f}"
    normalized["CV"] = f"{normalize_cv(safe_float(row.get('CV'))):.8f}"
    normalized["entropy"] = f"{clip01(safe_float(row.get('entropy')) / 8.0):.8f}"
    normalized["clump_count"] = f"{normalize_clump_count(safe_float(row.get('clump_count')), area_raw):.8f}"
    normalized["clump_density"] = f"{clip01(safe_float(row.get('clump_density')) / 0.2):.8f}"
    normalized["clump_dominance"] = f"{clip01(safe_float(row.get('clump_dominance'))):.8f}"
    return normalized


def normalize_dataset(raw_root: Path, output_root: Path) -> Tuple[int, int, int, Dict[str, int]]:
    slide_dirs = collect_slide_dirs(raw_root)
    all_patch_count = 0
    all_cell_count = 0
    area_mode_counts: Dict[str, int] = {}

    for input_dir in slide_dirs:
        slide_id = input_dir.name
        output_dir = output_root / slide_id
        output_dir.mkdir(parents=True, exist_ok=True)

        for patch_path in sorted(input_dir.glob("*.csv")):
            all_patch_count += 1
            destination = output_dir / patch_path.name
            with open(patch_path, newline="", encoding="utf-8") as src_handle:
                reader = csv.DictReader(src_handle)
                fieldnames = reader.fieldnames
                if fieldnames is None:
                    continue
                with open(destination, "w", newline="", encoding="utf-8") as dst_handle:
                    writer = csv.DictWriter(dst_handle, fieldnames=fieldnames)
                    writer.writeheader()
                    for patch_row in reader:
                        all_cell_count += 1
                        writer.writerow(normalize_row(patch_row, area_mode_counts))

    return len(slide_dirs), all_patch_count, all_cell_count, area_mode_counts


def save_metadata(
    raw_root: Path,
    output_root: Path,
    slide_count: int,
    patch_count: int,
    cell_count: int,
    area_mode_counts: Dict[str, int],
) -> None:
    metadata = {
        "split_csv": None,
        "fit_split": None,
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "slides_total": slide_count,
        "patches_total": patch_count,
        "cells_total_normalized": cell_count,
        "cell_type_mapping": FIXED_CELL_TYPE_MAPPING,
        "area_mode_counts": area_mode_counts,
        "normalization": {
            "x": "clip(x / 1024.0, 0, 1)",
            "y": "clip(y / 1024.0, 0, 1)",
            "cell_type": "fixed scalar mapping: Connective=0.2, Dead=0.4, Epithelial=0.6, Inflammatory=0.8, Neoplastic=1.0",
            "area": "area/(w*h) if explicit width/height exist, else log1p(area)/(1+log1p(area)) fallback",
            "ecc": "clip(ecc, 0, 1)",
            "solidity": "clip(solidity, 0, 1)",
            "aspect": "clip(1 - 1/max(aspect, 1), 0, 1)",
            "CV": "clip(CV/(1+CV), 0, 1)",
            "entropy": "clip(entropy / 8.0, 0, 1)",
            "clump_count": "clip(clump_count / max(1, floor(area/5)), 0, 1)",
            "clump_density": "clip(clump_density / 0.2, 0, 1)",
            "clump_dominance": "clip(clump_dominance, 0, 1)",
        },
    }
    metadata_path = output_root / "normalization_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Normalize all breast 16patch CSVs with fixed theory-based rules.")
    parser.add_argument(
        "--raw-root",
        default="/home/jy6923/Qgraph/data/breast/internal/raw/16patch",
    )
    parser.add_argument(
        "--output-root",
        default="/home/jy6923/Qgraph/data/breast/internal/preprocessed/16patch",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    processed_slide_count, processed_patch_count, processed_cell_count, area_mode_counts = normalize_dataset(
        raw_root=raw_root,
        output_root=output_root,
    )

    save_metadata(
        raw_root=raw_root,
        output_root=output_root,
        slide_count=processed_slide_count,
        patch_count=processed_patch_count,
        cell_count=processed_cell_count,
        area_mode_counts=area_mode_counts,
    )

    print(f"all_slides={processed_slide_count}")
    print(f"all_patches={processed_patch_count}")
    print(f"all_cells={processed_cell_count}")
    print(f"area_mode_counts={json.dumps(area_mode_counts, sort_keys=True)}")
    print(f"output_root={output_root}")


if __name__ == "__main__":
    main()
