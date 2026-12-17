"""Normalized [0, 1] polygon geometry validation and per-clip config persistence."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CLIP_CONFIG_DIR = WORKSPACE_ROOT / "configs" / "clips"

OCR_LABEL_TO_PROFILE = {
    "Quốc tế": "international",
    "Việt Nam": "vietnam",
}
PROFILE_TO_OCR_LABEL = {v: k for k, v in OCR_LABEL_TO_PROFILE.items()}


def map_ocr_label_to_profile(label: str) -> str:
    """Map Vietnamese UI label ('Quốc tế'/'Việt Nam') to runtime plate_profile."""
    if label in OCR_LABEL_TO_PROFILE:
        return OCR_LABEL_TO_PROFILE[label]
    low = label.strip().lower()
    if low in ("international", "vietnam"):
        return low
    raise ValueError(f"Chế độ OCR không hợp lệ: {label!r}")


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    """Check if closed segments p1-p2 and p3-p4 properly intersect."""

    def ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def has_self_intersection(points: list[tuple[float, float]]) -> bool:
    """Return True if any non-adjacent polygon edges intersect."""
    n = len(points)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = points[j], points[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def validate_polygon(points: Any) -> tuple[bool, str, list[tuple[float, float]]]:
    """Validate normalized [0, 1] polygon coordinates.

    Returns (is_valid, message, cleaned_points).
    """
    if not isinstance(points, (list, tuple, np.ndarray)):
        return False, "Đa giác chưa được khởi tạo.", []

    cleaned: list[tuple[float, float]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) != 2:
            return False, "Mỗi đỉnh đa giác phải gồm đúng 2 tọa độ (x, y).", []
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            return False, "Tọa độ đỉnh đa giác phải là số thực.", []
        if not (np.isfinite(x) and np.isfinite(y)):
            return False, "Tọa độ đa giác chứa giá trị không hợp lệ (NaN/Inf).", []
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False, "Tọa độ đa giác phải nằm trong khoảng chuẩn hóa [0, 1].", []
        cleaned.append((round(x, 6), round(y, 6)))

    if len(cleaned) < 3:
        return False, f"Cần tối thiểu 3 đỉnh để tạo vùng cấm (hiện có {len(cleaned)} đỉnh).", cleaned

    arr = np.asarray(cleaned, dtype=np.float32)
    area = float(cv2.contourArea(arr))
    if area < 1e-5:
        return False, "Diện tích vùng cấm quá nhỏ hoặc các điểm thẳng hàng. Vui lòng vẽ rộng hơn.", cleaned

    if has_self_intersection(cleaned):
        return False, "Các cạnh của đa giác đang tự cắt nhau. Hãy hoàn tác hoặc vẽ lại theo thứ tự vòng quanh.", cleaned

    return True, f"Đa giác hợp lệ ({len(cleaned)} đỉnh, diện tích {area * 100:.1f}% khung hình).", cleaned


def clip_config_key(video_name: str) -> str:
    """Create a filesystem-safe deterministic key for a clip filename."""
    stem = Path(video_name).stem
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("_")
    return safe or "clip_default"


def get_clip_config_path(video_name: str, config_dir: Path | None = None) -> Path:
    base = Path(config_dir) if config_dir else CLIP_CONFIG_DIR
    return base / f"{clip_config_key(video_name)}.json"


def save_clip_config(
    video_name: str,
    *,
    polygon: list[tuple[float, float]],
    zone_name: str,
    dwell_seconds: float,
    plate_profile: str,
    config_dir: Path | None = None,
) -> Path:
    """Save normalized polygon and detection settings for a specific clip."""
    ok, msg, cleaned = validate_polygon(polygon)
    if not ok:
        raise ValueError(msg)
    path = get_clip_config_path(video_name, config_dir=config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_name": Path(video_name).name,
        "zone_name": str(zone_name).strip() or "cấm đỗ A",
        "dwell_seconds": float(dwell_seconds),
        "plate_profile": map_ocr_label_to_profile(plate_profile),
        "polygon": [[x, y] for x, y in cleaned],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_clip_config(video_name: str, config_dir: Path | None = None) -> dict[str, Any] | None:
    """Load saved per-clip configuration if present and valid."""
    path = get_clip_config_path(video_name, config_dir=config_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pts = [(float(p[0]), float(p[1])) for p in data.get("polygon", [])]
        ok, _, cleaned = validate_polygon(pts)
        data["polygon"] = cleaned if ok else []
        data["plate_profile"] = map_ocr_label_to_profile(data.get("plate_profile", "international"))
        data["dwell_seconds"] = float(data.get("dwell_seconds", 8.0))
        data["zone_name"] = str(data.get("zone_name", "cấm đỗ A")).strip() or "cấm đỗ A"
        return data
    except Exception:
        return None
