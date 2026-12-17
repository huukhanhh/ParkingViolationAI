"""Video discovery, metadata inspection, decode validation, and Unicode-safe annotation."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEMO_VIDEOS_DIR = WORKSPACE_ROOT / "demo_videos"
UPLOADED_VIDEOS_DIR = WORKSPACE_ROOT / "local_data" / "uploads"

VEHICLE_CLASS_VI = {
    "car": "Ô tô",
    "motorcycle": "Xe máy",
}

STATUS_STYLE_BGR = {
    "detected": (235, 130, 52),   # Vivid blue
    "watch": (11, 158, 245),      # Amber / Orange
    "alert": (68, 68, 239),       # Bright Red
}

STATUS_STYLE_RGB = {
    "detected": (52, 130, 235),
    "watch": (245, 158, 11),
    "alert": (239, 68, 68),
}

STATUS_TEXT_VI = {
    "detected": "Đang theo dõi",
    "watch": "Đang dừng trong vùng",
    "alert": "CẢNH BÁO VI PHẠM",
}


@dataclass
class VideoInfo:
    path: Path
    name: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    ok: bool = True
    error: str = ""


def format_timestamp(seconds: float) -> str:
    """Format seconds into mm:ss.s string."""
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def discover_demo_videos(workspace_root: Path | None = None) -> list[Path]:
    """List MP4 clips in demo_videos/ and workspace root."""
    root = Path(workspace_root) if workspace_root else WORKSPACE_ROOT
    demo_dir = root / "demo_videos"
    demo_dir.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []
    seen: set[str] = set()
    for folder in (demo_dir, root):
        if not folder.is_dir():
            continue
        for ext in ("*.mp4", "*.MP4", "*.mov", "*.mkv", "*.avi"):
            for p in sorted(folder.glob(ext)):
                key = str(p.resolve())
                if key not in seen:
                    seen.add(key)
                    found.append(p)
    return found


def save_uploaded_video(file_bytes: bytes, filename: str) -> Path:
    """Save an uploaded video file locally inside local_data/uploads/."""
    UPLOADED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = UPLOADED_VIDEOS_DIR / safe_name
    dest.write_bytes(file_bytes)
    return dest


def inspect_video(video_path: Path) -> VideoInfo:
    """Read video metadata and verify the first frame can actually be decoded."""
    path = Path(video_path)
    if not path.is_file():
        return VideoInfo(
            path=path,
            name=path.name,
            width=0,
            height=0,
            fps=0.0,
            frame_count=0,
            duration_s=0.0,
            ok=False,
            error=f"Không tìm thấy tệp video: {path}",
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return VideoInfo(
            path=path,
            name=path.name,
            width=0,
            height=0,
            fps=0.0,
            frame_count=0,
            duration_s=0.0,
            ok=False,
            error=(
                f"Không thể mở hoặc giải mã video '{path.name}'. "
                "Vui lòng kiểm tra định dạng MP4 (H.264/MPEG-4) hoặc tệp bị lỗi."
            ),
        )

    try:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return VideoInfo(
                path=path,
                name=path.name,
                width=0,
                height=0,
                fps=0.0,
                frame_count=0,
                duration_s=0.0,
                ok=False,
                error=(
                    f"Video '{path.name}' mở được nhưng không giải mã được khung hình đầu tiên. "
                    "Có thể codec video không được OpenCV hỗ trợ hoặc tệp bị hỏng."
                ),
            )

        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.1 or fps > 240.0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            # Count frames safely if container metadata omits frame count
            count = 1
            while True:
                ok_f = cap.grab()
                if not ok_f:
                    break
                count += 1
                if count > 100000:
                    break
            frame_count = count
        duration_s = frame_count / fps if fps > 0 else 0.0
        return VideoInfo(
            path=path,
            name=path.name,
            width=w,
            height=h,
            fps=fps,
            frame_count=frame_count,
            duration_s=duration_s,
            ok=True,
        )
    finally:
        cap.release()


def read_video_frame(video_path: Path, frame_index: int = 0) -> tuple[np.ndarray | None, str]:
    """Read a specific BGR frame from a video for preview."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None, f"Không thể mở video '{Path(video_path).name}' để đọc khung hình xem trước."
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return None, "Không giải mã được khung hình xem trước từ video."
        return frame, ""
    finally:
        cap.release()


def encode_frame_jpeg_b64(frame_bgr: np.ndarray, max_width: int = 1100, quality: int = 84) -> tuple[str, int, int]:
    """Encode BGR image as base64 data URI JPEG for the interactive canvas."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr
    if w > max_width:
        scale = max_width / float(w)
        out = cv2.resize(frame_bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Không thể mã hóa khung hình xem trước sang JPEG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", w, h


@lru_cache(maxsize=16)
def _load_unicode_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Windows/Linux font with full Vietnamese diacritic support."""
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_zone_preview(
    frame_bgr: np.ndarray,
    polygon: list[tuple[float, float]],
    zone_name: str = "cấm đỗ A",
) -> np.ndarray:
    """Render polygon zone preview onto a copy of frame_bgr (returned as BGR)."""
    out = frame_bgr.copy()
    if not polygon:
        return out
    h, w = out.shape[:2]
    pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in polygon], dtype=np.int32)

    if len(pts) >= 3:
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color=(36, 99, 235))  # BGR reddish-blue tint -> use red-amber zone
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color=(45, 75, 235))
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
        cv2.polylines(out, [pts], isClosed=True, color=(50, 80, 255), thickness=max(2, w // 420))
    elif len(pts) == 2:
        cv2.line(out, tuple(pts[0]), tuple(pts[1]), (50, 80, 255), max(2, w // 420))

    for idx, (px, py) in enumerate(pts, start=1):
        cv2.circle(out, (int(px), int(py)), max(5, w // 180), (255, 255, 255), -1)
        cv2.circle(out, (int(px), int(py)), max(4, w // 220), (40, 60, 235), -1)

    if len(pts) >= 3:
        pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        font_size = max(16, min(28, w // 48))
        font = _load_unicode_font(font_size)
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.min(pts[:, 1]))
        label = f"Vùng cấm: {zone_name}"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = max(8, min(w - tw - 16, cx - tw // 2))
        ty = max(8, cy - th - 14)
        draw.rounded_rectangle([tx - 6, ty - 4, tx + tw + 8, ty + th + 6], radius=6, fill=(220, 38, 38))
        draw.text((tx, ty), label, font=font, fill=(255, 255, 255))
        out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return out


def annotate_runtime_frame(
    frame_bgr: np.ndarray,
    *,
    polygon: list[tuple[float, float]],
    zone_name: str,
    tracks: list[dict[str, Any]],
    timestamp_s: float,
    dwell_threshold_s: float,
    plate_profile: str,
    debug_mode: bool = False,
    zones: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Draw polygon, color-coded vehicle boxes, Track IDs, check points, dwell timers, and optional debug HUD."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    has_alert = any(t.get("status") == "alert" for t in tracks)
    has_watch = any(t.get("status") == "watch" for t in tracks)

    zone_list = list(zones) if zones else [{"name": zone_name, "polygon": polygon}]
    zone_hud_name = ", ".join(str(z["name"]) for z in zone_list)

    def _zone_tracks(zone_idx: int) -> list[dict[str, Any]]:
        return [
            t
            for t in tracks
            if t.get("inside") and (len(zone_list) == 1 or int(t.get("zone_index", 0)) == zone_idx)
        ]

    def _zone_color(zone_idx: int) -> tuple[int, int, int]:
        zt = _zone_tracks(zone_idx)
        if any(t.get("status") == "alert" for t in zt):
            return (68, 68, 239)
        if zt:
            return (11, 158, 245)
        return (90, 120, 235)

    # 1. Draw every forbidden zone polygon in exact (w, h) frame coordinates
    for z_idx, zone in enumerate(zone_list):
        zpoly = zone["polygon"]
        if len(zpoly) < 3:
            continue
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in zpoly], dtype=np.int32)
        zone_bgr = _zone_color(z_idx)
        z_alert = zone_bgr == (68, 68, 239)
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color=zone_bgr)
        cv2.addWeighted(overlay, 0.22 if z_alert else 0.16, out, 0.78 if z_alert else 0.84, 0, out)
        cv2.polylines(out, [pts], isClosed=True, color=zone_bgr, thickness=max(2, w // 380))
        if debug_mode:
            for px, py in pts:
                cv2.circle(out, (int(px), int(py)), 5, (255, 255, 255), -1)
                cv2.circle(out, (int(px), int(py)), 3, zone_bgr, -1)

    # 2. Draw vehicle bounding boxes + EXACT check point used for pointPolygonTest
    thickness = max(2, w // 420)
    for tr in tracks:
        status = tr.get("status", "detected")
        color_bgr = STATUS_STYLE_BGR.get(status, STATUS_STYLE_BGR["detected"])
        x1, y1, x2, y2 = [int(v) for v in tr["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, thickness + (1 if status == "alert" else 0))

        # Exact check point from pipeline (fallback to center if absent)
        cp = tr.get("check_point")
        if cp is not None:
            ax, ay = int(round(cp[0])), int(round(cp[1]))
        else:
            ax, ay = int((x1 + x2) / 2), int((y1 + y2) / 2)

        if debug_mode:
            # High-contrast bullseye crosshair on the exact point tested against ROI
            pt_col = (0, 255, 255) if tr.get("inside") else (255, 200, 0)
            cv2.circle(out, (ax, ay), 8, (15, 23, 42), -1)
            cv2.circle(out, (ax, ay), 6, pt_col, -1)
            cv2.line(out, (ax - 12, ay), (ax + 12, ay), pt_col, 2)
            cv2.line(out, (ax, ay - 12), (ax, ay + 12), pt_col, 2)
        else:
            cv2.circle(out, (ax, ay), max(4, w // 220), (255, 255, 255), -1)
            cv2.circle(out, (ax, ay), max(3, w // 300), color_bgr, -1)

    # 3. Draw Vietnamese Unicode labels cleanly using Pillow
    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_size = max(14, min(21, w // 58))
    small_font_size = max(12, min(17, w // 70))
    font = _load_unicode_font(font_size)
    small_font = _load_unicode_font(small_font_size)

    # Top-left HUD bar
    ocr_vi = "Quốc tế" if plate_profile == "international" else "Việt Nam"
    hud_lines = [
        f"Vùng: {zone_hud_name}  |  Thời điểm: {format_timestamp(timestamp_s)}  |  Ngưỡng: {dwell_threshold_s:.1f}s  |  OCR: {ocr_vi}"
    ]
    if debug_mode:
        cp_mode = tracks[0].get("check_point_mode", "center") if tracks else "center"
        cp_name = "Tâm (cx, cy)" if cp_mode == "center" else "Đáy giữa (cx, y2)"
        hud_lines.append(
            f"DEBUG · Khung: {w}×{h}px · Điểm kiểm tra: {cp_name} · Hệ tọa độ ROI & hộp xe đồng bộ"
        )

    hud_w = max(draw.textbbox((0, 0), ln, font=small_font)[2] for ln in hud_lines)
    hud_h = sum(draw.textbbox((0, 0), ln, font=small_font)[3] + 5 for ln in hud_lines)
    draw.rounded_rectangle([10, 10, 26 + hud_w, 18 + hud_h], radius=6, fill=(15, 23, 42))
    cy_hud = 14
    for idx_h, ln in enumerate(hud_lines):
        draw.text(
            (18, cy_hud),
            ln,
            font=small_font,
            fill=(250, 204, 21) if idx_h > 0 else (248, 250, 252),
        )
        cy_hud += draw.textbbox((0, 0), ln, font=small_font)[3] + 5

    # Zone labels near the top of each polygon
    for z_idx, zone in enumerate(zone_list):
        zpoly = zone["polygon"]
        if len(zpoly) < 3:
            continue
        pts_px = np.array([[int(round(x * w)), int(round(y * h))] for x, y in zpoly], dtype=np.int32)
        zx = int(np.mean(pts_px[:, 0]))
        zy = int(np.min(pts_px[:, 1]))
        zlabel = f"VÙNG CẤM: {zone['name']}"
        zb = draw.textbbox((0, 0), zlabel, font=small_font)
        zw, zh = zb[2] - zb[0], zb[3] - zb[1]
        ztx = max(10, min(w - zw - 18, zx - zw // 2))
        zty = max(24 + hud_h, zy - zh - 10)
        zt = _zone_tracks(z_idx)
        z_has_alert = any(t.get("status") == "alert" for t in zt)
        zbg = (220, 38, 38) if z_has_alert else (217, 119, 6) if zt else (37, 99, 235)
        draw.rounded_rectangle([ztx - 6, zty - 3, ztx + zw + 8, zty + zh + 5], radius=5, fill=zbg)
        draw.text((ztx, zty), zlabel, font=small_font, fill=(255, 255, 255))

    # Per-track labels
    for tr in tracks:
        status = tr.get("status", "detected")
        color_rgb = STATUS_STYLE_RGB.get(status, STATUS_STYLE_RGB["detected"])
        x1, y1, x2, y2 = [int(v) for v in tr["box"]]
        tid = tr["track_id"]
        cls_vi = VEHICLE_CLASS_VI.get(tr.get("vehicle_class", ""), str(tr.get("vehicle_class", "")))
        elapsed = float(tr.get("elapsed_s", 0.0))
        plate = tr.get("plate")
        conf = tr.get("confidence")

        if debug_mode:
            in_tag = "TRONG VÙNG" if tr.get("inside") else "NGOÀI VÙNG"
            conf_txt = f" ({conf:.2f})" if conf is not None else ""
            line1 = f"ID #{tid} · {cls_vi}{conf_txt} · {in_tag}"
            line2 = f"Đứng yên: {elapsed:.1f}s/{dwell_threshold_s:.0f}s · Dịch: {tr.get('drift_px', 0.0):.0f}px · IoU: {tr.get('anchor_iou', 1.0):.2f}"
            lines = [line1, line2]
            reason = str(tr.get("reset_reason", "")).strip()
            if reason:
                lines.append(f"Trạng thái/Reset: {reason}")
            if tr.get("inside"):
                lines.append(f"Biển: {plate}" if plate else "Chưa đọc được biển số trên camera")
        else:
            if tr.get("inside"):
                line1 = f"ID #{tid} · {cls_vi} · {elapsed:.1f}s/{dwell_threshold_s:.0f}s"
                plate_label = f"Biển: {plate}" if plate else "Chưa đọc được biển số trên camera"
                lines = [line1, plate_label]
            else:
                lines = [f"ID #{tid} · {cls_vi}"]

        active_font = small_font if debug_mode else font
        widths, heights = [], []
        for ln in lines:
            b = draw.textbbox((0, 0), ln, font=active_font)
            widths.append(b[2] - b[0])
            heights.append(b[3] - b[1])
        box_w = max(widths) + 12
        box_h = sum(heights) + 5 * len(lines) + 6
        lx = max(4, min(w - box_w - 4, x1))
        ly = y1 - box_h - 4
        if ly < 24 + hud_h:
            ly = min(h - box_h - 4, y1 + 4)

        draw.rounded_rectangle([lx, ly, lx + box_w, ly + box_h], radius=5, fill=color_rgb)
        cur_y = ly + 4
        for ln, lh in zip(lines, heights):
            draw.text((lx + 6, cur_y), ln, font=active_font, fill=(255, 255, 255))
            cur_y += lh + 5

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_zones_preview(frame_bgr: np.ndarray, zones: list[dict[str, Any]]) -> np.ndarray:
    """Render every forbidden zone (with its own name label) on a copy of frame_bgr."""
    out = frame_bgr.copy()
    for zone in zones:
        polygon = zone.get("polygon") or []
        if polygon:
            out = draw_zone_preview(out, polygon, zone_name=str(zone.get("name", "")))
    return out
