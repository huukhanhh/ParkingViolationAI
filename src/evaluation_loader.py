"""Evaluation CSV/JSON loader with graceful missing-file and missing-column reporting."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class TableLoadResult:
    rel_path: str
    exists: bool
    df: pd.DataFrame | None = None
    missing_columns: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.exists and self.df is not None and not self.error


def load_csv_checked(runtime_dir: Path, rel_path: str, required_cols: list[str] | None = None) -> TableLoadResult:
    """Load a CSV relative to runtime_dir and check expected columns."""
    full_path = Path(runtime_dir) / rel_path
    if not full_path.is_file():
        return TableLoadResult(
            rel_path=rel_path,
            exists=False,
            error=f"Thiếu tệp CSV: `{rel_path}` trong gói runtime.",
        )
    try:
        df = pd.read_csv(full_path)
    except Exception as exc:
        return TableLoadResult(
            rel_path=rel_path,
            exists=True,
            error=f"Không thể đọc tệp `{rel_path}`: {exc}",
        )

    missing_cols: list[str] = []
    if required_cols:
        for col in required_cols:
            if col not in df.columns:
                missing_cols.append(col)

    return TableLoadResult(
        rel_path=rel_path,
        exists=True,
        df=df,
        missing_columns=missing_cols,
    )


def load_json_optional(runtime_dir: Path, rel_path: str) -> dict[str, Any]:
    full_path = Path(runtime_dir) / rel_path
    if not full_path.is_file():
        return {}
    try:
        return json.loads(full_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_all_evaluation_data(runtime_dir: Path) -> dict[str, Any]:
    """Load all evaluation tables and metadata from the runtime directory."""
    root = Path(runtime_dir)
    return {
        "runtime_manifest": load_json_optional(root, "runtime_manifest.json"),
        "training_config": load_json_optional(root, "training_config.json"),
        "dataset_manifest": load_json_optional(root, "dataset_manifest.json"),
        "plates_manifest": load_json_optional(root, "alpr/plates_manifest.json"),
        "plate_selection": load_json_optional(root, "alpr/plate_selection.json"),
        "eval_protocol": load_json_optional(root, "evaluation/protocol.json"),
        "vehicle_by_source": load_csv_checked(
            root,
            "evaluation/metrics_by_source.csv",
            required_cols=["source", "model", "images", "mAP50", "mAP50_95", "precision", "recall", "f1"],
        ),
        "vehicle_per_class": load_csv_checked(
            root,
            "evaluation/metrics_per_class.csv",
            required_cols=["source", "model", "class", "AP50", "AP50_95", "ground_truth", "precision", "recall", "f1"],
        ),
        "training_log": load_csv_checked(
            root,
            "training_log.csv",
            required_cols=["epoch", "train/box_loss", "val/box_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)"],
        ),
        "plate_metrics": load_csv_checked(
            root,
            "alpr/plate_detection_metrics.csv",
            required_cols=["model", "region", "images", "mAP50", "mAP50_95", "precision", "recall"],
        ),
        "plate_by_region": load_csv_checked(
            root,
            "alpr/plate_detection_by_region.csv",
            required_cols=["model", "region", "images", "mAP50", "mAP50_95", "precision", "recall"],
        ),
        "ocr_test_by_region": load_csv_checked(
            root,
            "alpr/ocr_test_by_region.csv",
            required_cols=["model", "region", "crop_count", "exact_match", "cer", "coverage"],
        ),
        "ocr_val_by_region": load_csv_checked(
            root,
            "alpr/ocr_validation_by_region.csv",
            required_cols=["model", "region", "crop_count", "exact_match", "cer", "coverage"],
        ),
        "ocr_test_metrics": load_csv_checked(
            root,
            "alpr/ocr_test_metrics.csv",
            required_cols=["model", "layout", "crop_count", "exact_match", "cer", "coverage"],
        ),
        "international_scene_ocr": load_csv_checked(
            root,
            "alpr/international_scene_ocr.csv",
            required_cols=["region", "images", "localization_at_50", "exact_scene_read"],
        ),
    }
