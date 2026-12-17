"""Robust ParkingAI tracking, jitter-tolerant dwell timing, ALPR & debug telemetry pipeline.

Uses the exact weights and ALPR helpers (PlateReader, choose_plate, vietnamese_alert)
from the verified runtime package (`ParkingAI_ALPR_Runtime`), while adding:
- Coordinate-safe polygon membership checked on EVERY frame with a valid track (including t=0).
- Configurable check point (`center` default for overhead/diagonal CCTV, or `bottom_center`).
- Jitter-tolerant stationary detection (drift threshold + anchor IoU + consecutive move streak)
  and brief occlusion tolerance (`track_timeout=2.5s`) so parked vehicles do not reset to 0s.
- Degenerate full-frame box filtering (`area > 55%` of frame).
- Per-track debug telemetry (`check_point`, `inside`, `drift_px`, `max_drift_px`,
  `anchor_iou`, `reset_reason`, `confidence`) for the toggleable Debug overlay.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.runtime_manager import load_parkingai_module

CHECK_POINT_MODES = {
    "center": "Tâm hộp xe (cx, cy)",
    "bottom_center": "Cạnh dưới giữa (cx, y2)",
}


def compute_box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / max(1, union))


def compute_check_point(
    box: tuple[int, int, int, int],
    mode: str = "center",
) -> tuple[float, float]:
    """Compute the exact pixel point used for point-in-polygon zone checks."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    if mode == "bottom_center":
        return (cx, float(y2))
    cy = (y1 + y2) / 2.0
    return (cx, cy)


class ParkingPipeline:
    """One video run per instance. Produces the same core output schema as ParkingAI plus debug fields."""

    def __init__(
        self,
        runtime_dir: str | Path,
        *,
        polygon: list[tuple[float, float]] | list[list[float]] | None = None,
        zone_name: str = "cấm đỗ A",
        zones: list[dict[str, Any]] | None = None,
        dwell_seconds: float = 8.0,
        plate_profile: str = "international",
        device: str = "cpu",
        vehicle_imgsz: int = 320,
        vehicle_conf: float = 0.18,
        track_timeout: float = 2.5,
        check_point_mode: str = "center",
        drift_ratio: float = 0.12,
        min_drift_px: float = 12.0,
        depart_drift_ratio: float = 0.24,
        depart_iou_floor: float = 0.35,
        move_confirm_frames: int = 2,
        depart_confirm_frames: int = 3,
        max_frame_area_ratio: float = 0.55,
    ):
        from ultralytics import YOLO

        root = Path(runtime_dir)
        card = json.loads((root / "runtime_manifest.json").read_text(encoding="utf-8"))
        names = card["assets"]

        self._rt_mod = load_parkingai_module(root)
        self.vehicle = YOLO(str(root / names["vehicle"]))
        if set(self.vehicle.names.values()) != {"car", "motorcycle"}:
            raise ValueError("Gói cần checkpoint xe ParkingAI hai lớp (car, motorcycle).")

        setting = card.get("ocr_profiles", {}).get(plate_profile)
        if setting is None:
            if plate_profile != "international" or "ocr_profiles" in card:
                raise ValueError("Chọn plate_profile là international hoặc vietnam.")
            setting = {"file": names["ocr"], "model": card["selected_ocr"]}

        self.reader = self._rt_mod.PlateReader(
            root / names["plate"],
            root / setting["file"],
            setting["model"],
            device=device,
            plate_imgsz=card["plate_imgsz"],
        )
        self.ocr_min_confidence = float(card["thresholds"]["ocr"])
        self.zone_name = str(zone_name)
        self.dwell = float(dwell_seconds)
        self.device = str(device)
        self.size = int(vehicle_imgsz)
        self.vehicle_conf = float(vehicle_conf)
        self.timeout = float(track_timeout)
        self.check_point_mode = check_point_mode if check_point_mode in CHECK_POINT_MODES else "center"
        self.drift_ratio = float(drift_ratio)
        self.min_drift_px = float(min_drift_px)
        self.depart_drift_ratio = float(depart_drift_ratio)
        self.depart_iou_floor = float(depart_iou_floor)
        self.move_confirm_frames = max(1, int(move_confirm_frames))
        self.depart_confirm_frames = max(1, int(depart_confirm_frames))
        self.max_frame_area_ratio = float(max_frame_area_ratio)

        # One or several forbidden zones. `polygon` + `zone_name` stays supported for a single zone.
        if zones is None:
            if polygon is None:
                raise ValueError("Cần cung cấp polygon hoặc zones.")
            zones = [{"name": zone_name, "polygon": polygon}]
        if not zones:
            raise ValueError("Cần ít nhất một vùng cấm.")
        self.zones: list[dict[str, Any]] = []
        for idx, zone in enumerate(zones):
            poly = np.asarray(zone["polygon"], dtype=np.float32)
            if (
                poly.ndim != 2
                or poly.shape[1] != 2
                or len(poly) < 3
                or not np.isfinite(poly).all()
                or poly.min() < 0
                or poly.max() > 1
                or cv2.contourArea(poly) < 1e-5
            ):
                raise ValueError(f"Vùng #{idx + 1} phải là đa giác hợp lệ trong [0, 1].")
            self.zones.append({"name": str(zone.get("name") or f"cấm đỗ {idx + 1}"), "polygon": poly})
        if not 0 < self.dwell or not 0 < self.timeout:
            raise ValueError("Thời gian phải dương.")
        self.polygon = self.zones[0]["polygon"]
        self.zone_name = self.zones[0]["name"]

        self.states: dict[int, dict[str, Any]] = {}
        self.serial: int = 0
        self.time: float | None = None

    @staticmethod
    def _intersection(a: tuple[int, int, int, int], b: Any) -> float:
        return float(
            max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        )

    def _new_state(
        self,
        *,
        t: float,
        point: np.ndarray,
        box: tuple[int, int, int, int],
        inside: bool,
        reset_reason: str,
    ) -> dict[str, Any]:
        return {
            "seen": t,
            "inside": inside,
            "anchor": point.copy(),
            "anchor_box": box,
            "still_since": t if inside else None,
            "move_streak": 0,
            "outside_streak": 0,
            "reads": deque(maxlen=7),
            "next_read": t,
            "event": None,
            "spoken": False,
            "last_reset_reason": reset_reason,
        }

    def _zone_list(self) -> list[dict[str, Any]]:
        zones = getattr(self, "zones", None)
        if zones:
            return zones
        return [{"name": self.zone_name, "polygon": self.polygon}]

    def process_frame(self, bgr: np.ndarray, timestamp: float) -> dict[str, Any]:
        t = float(timestamp)
        if not np.isfinite(t) or t < 0 or (self.time is not None and t <= self.time):
            raise ValueError("timestamp phải tăng theo thời gian video.")
        self.time = t

        h, w = bgr.shape[:2]
        frame_area = float(max(1, w * h))
        wh = np.array([w, h], dtype=np.float32)
        zone_defs = self._zone_list()
        rois = [(z["name"], z["polygon"] * wh) for z in zone_defs]

        output = self.vehicle.track(
            bgr,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.size,
            device=self.device,
            conf=self.vehicle_conf,
            verbose=False,
        )[0].boxes

        raw_ids = [] if output.id is None else output.id.int().cpu().tolist()
        raw_xy = output.xyxy.cpu().numpy() if len(raw_ids) else np.zeros((0, 4), dtype=np.float32)
        raw_labels = output.cls.int().cpu().tolist() if len(raw_ids) else []
        raw_confs = (
            output.conf.cpu().tolist()
            if (len(raw_ids) and getattr(output, "conf", None) is not None)
            else [1.0] * len(raw_ids)
        )

        # Filter degenerate full-frame detections (e.g. >55% of image area)
        valid_indices: list[int] = []
        valid_boxes: list[tuple[int, int, int, int]] = []
        for i in range(len(raw_ids)):
            x1, y1, x2, y2 = raw_xy[i].clip([0, 0, 0, 0], [w, h, w, h]).astype(int).tolist()
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            if (bw * bh) / frame_area > self.max_frame_area_ratio:
                continue
            valid_indices.append(i)
            valid_boxes.append((x1, y1, x2, y2))

        active_ids = {raw_ids[i] for i in valid_indices}
        tracks: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        closed: list[int] = []

        # Expire tracks missing beyond track_timeout
        for tid in set(self.states).difference(active_ids):
            if t - self.states[tid]["seen"] > self.timeout:
                prior = self.states.pop(tid)
                if prior["event"]:
                    closed.append(prior["event"])

        for k, idx in enumerate(valid_indices):
            tid = raw_ids[idx]
            box = valid_boxes[k]
            x1, y1, x2, y2 = box
            cls = self.vehicle.names[raw_labels[idx]]
            det_conf = float(raw_confs[idx])

            pt_tuple = compute_check_point(box, self.check_point_mode)
            point = np.array(pt_tuple, dtype=np.float32)
            # Pick the zone containing the check point (or the nearest zone for edge tolerance)
            zone_dists = [float(cv2.pointPolygonTest(r, pt_tuple, True)) for _, r in rois]
            zone_idx = int(np.argmax(zone_dists))
            signed_dist = zone_dists[zone_idx]
            inside_raw = signed_dist >= 0.0
            zone_label = rois[zone_idx][0]

            bw, bh = x2 - x1, y2 - y1
            max_drift = max(self.min_drift_px, min(bw, bh) * self.drift_ratio)

            state = self.states.get(tid)
            if (
                state is not None
                and inside_raw
                and state.get("inside")
                and state.get("zone_idx", zone_idx) != zone_idx
            ):
                # Vehicle moved from one forbidden zone straight into another: end the old zone's alert
                if state["event"]:
                    closed.append(state["event"])
                del self.states[tid]
                state = None
            drift_px = 0.0
            anchor_iou = 1.0
            reset_reason = ""

            if state is None:
                # Very first frame this track is seen -> evaluate zone immediately!
                reset_reason = "Bắt đầu đếm trong vùng" if inside_raw else "Ngoài vùng cấm"
                state = self._new_state(
                    t=t,
                    point=point,
                    box=box,
                    inside=inside_raw,
                    reset_reason=reset_reason,
                )
                self.states[tid] = state
                inside = inside_raw
            else:
                gap = t - state["seen"]
                if gap > self.timeout:
                    if state["event"]:
                        closed.append(state["event"])
                    reset_reason = f"Mất dấu quá {self.timeout:.1f}s ({gap:.1f}s)"
                    state = self._new_state(
                        t=t,
                        point=point,
                        box=box,
                        inside=inside_raw,
                        reset_reason=reset_reason,
                    )
                    self.states[tid] = state
                    inside = inside_raw
                else:
                    state["seen"] = t
                    if not inside_raw:
                        # Tolerate 1-frame boundary jitter within 8px of polygon edge if previously inside
                        if state["inside"] and signed_dist > -8.0 and state["outside_streak"] < 1:
                            state["outside_streak"] += 1
                            inside = True
                            reset_reason = "Rung nhẹ sát mép vùng (giữ bộ đếm)"
                        else:
                            if state["event"]:
                                closed.append(state["event"])
                                reset_reason = "Xe rời vùng → đóng cảnh báo"
                            elif state["inside"]:
                                reset_reason = "Xe rời vùng cấm"
                            else:
                                reset_reason = "Ngoài vùng cấm"
                            state = self._new_state(
                                t=t,
                                point=point,
                                box=box,
                                inside=False,
                                reset_reason=reset_reason,
                            )
                            self.states[tid] = state
                            inside = False
                    else:
                        state["outside_streak"] = 0
                        inside = True
                        if not state["inside"] or state["still_since"] is None:
                            # Track just entered the forbidden zone
                            reset_reason = "Xe mới vào vùng cấm"
                            state = self._new_state(
                                t=t,
                                point=point,
                                box=box,
                                inside=True,
                                reset_reason=reset_reason,
                            )
                            self.states[tid] = state
                        else:
                            # Already inside -> separate settling check (watch) vs departure check (active alert)
                            drift_px = float(np.linalg.norm(point - state["anchor"]))
                            anchor_iou = compute_box_iou(box, state["anchor_box"])
                            if state["event"] is None:
                                # Settling phase: require tight stability so still_since locks right when vehicle truly stops
                                is_still = drift_px <= max_drift
                                need_frames = self.move_confirm_frames
                                big_jump = drift_px > max_drift * 2.0 and anchor_iou < 0.35
                            else:
                                # Active alert phase: tolerate temporary partial occlusion (e.g. pedestrian walking by)
                                # as long as the vehicle stays overlapping its parked footprint
                                depart_drift = max(self.min_drift_px * 1.6, min(bw, bh) * self.depart_drift_ratio)
                                is_still = (drift_px <= depart_drift) or (anchor_iou >= self.depart_iou_floor)
                                need_frames = self.depart_confirm_frames
                                big_jump = drift_px > depart_drift * 2.0 and anchor_iou < 0.15

                            if is_still:
                                state["move_streak"] = 0
                                # Keep anchor FIXED during settling (watch) so slowly creeping cars reset properly;
                                # only allow gentle smoothing once already parked & alerting.
                                if state["event"] is not None and drift_px <= max_drift * 0.45:
                                    state["anchor"] = 0.90 * state["anchor"] + 0.10 * point
                                reset_reason = ""
                            else:
                                state["move_streak"] += 1
                                if big_jump or state["move_streak"] >= need_frames:
                                    if state["event"]:
                                        closed.append(state["event"])
                                        reset_reason = (
                                            f"Xe di chuyển lại ({drift_px:.0f}px, IoU {anchor_iou:.2f}) → đóng cảnh báo"
                                        )
                                    else:
                                        reset_reason = f"Xe đang di chuyển ({drift_px:.0f}px, IoU {anchor_iou:.2f})"
                                    state.update(
                                        anchor=point.copy(),
                                        anchor_box=box,
                                        still_since=t,
                                        move_streak=0,
                                        event=None,
                                        spoken=False,
                                        reads=deque(maxlen=7),
                                        next_read=t,
                                        last_reset_reason=reset_reason,
                                    )
                                else:
                                    reset_reason = f"Nghi rung khung ({drift_px:.0f}px, chờ xác nhận)"

            state["zone_idx"] = zone_idx
            if reset_reason:
                state["last_reset_reason"] = reset_reason
                state["last_reset_time"] = t
            elif inside and state["still_since"] is not None and (t - state["still_since"]) >= 1.0:
                state["last_reset_reason"] = f"Đứng yên ổn định (từ {state['still_since']:.1f}s)"

            elapsed = (t - state["still_since"]) if (inside and state["still_since"] is not None) else 0.0

            # Preserve exact ALPR plate reading & multi-frame voting from runtime
            if inside and t >= state["next_read"] and not state["spoken"]:
                state["next_read"] = t + 0.35
                area = max(1, bw * bh)
                ambiguous = any(
                    other_k != k and self._intersection(box, other_box) / area > 0.20
                    for other_k, other_box in enumerate(valid_boxes)
                )
                if not ambiguous:
                    reading = self.reader.read(bgr[y1:y2, x1:x2])
                    if reading:
                        state["reads"].append(reading)

            chosen = self._rt_mod.choose_plate(state["reads"], self.ocr_min_confidence)
            triggered = inside and elapsed >= self.dwell

            if triggered and not state["event"]:
                self.serial += 1
                state["event"] = self.serial
                alerts.append(
                    {
                        "event_id": self.serial,
                        "track_id": tid,
                        "second": t,
                        "elapsed_s": elapsed,
                        "zone": zone_label,
                        "phase": "created",
                        "vehicle_class": cls,
                        "plate": chosen["plate"] if chosen else None,
                    }
                )
            if triggered and chosen and not state["spoken"]:
                state["spoken"] = True
                alerts.append(
                    {
                        "event_id": state["event"],
                        "track_id": tid,
                        "second": t,
                        "elapsed_s": elapsed,
                        "zone": zone_label,
                        "phase": "announce",
                        "vehicle_class": cls,
                        "plate": chosen["plate"],
                        "confidence": chosen["confidence"],
                        "plate_image": chosen["image"],
                        "alert_text": self._rt_mod.vietnamese_alert(chosen["plate"], zone_label),
                        "speech_text": self._rt_mod.vietnamese_alert(chosen["plate"], zone_label, True),
                    }
                )

            tracks.append(
                {
                    "track_id": tid,
                    "vehicle_class": cls,
                    "box": box,
                    "confidence": det_conf,
                    "check_point": (round(pt_tuple[0], 1), round(pt_tuple[1], 1)),
                    "check_point_mode": self.check_point_mode,
                    "inside": inside,
                    "zone": zone_label if inside else "",
                    "zone_index": zone_idx if inside else -1,
                    "elapsed_s": elapsed,
                    "still_since": state["still_since"],
                    "drift_px": round(drift_px, 1),
                    "max_drift_px": round(max_drift, 1),
                    "anchor_iou": round(anchor_iou, 2),
                    "reset_reason": reset_reason or state.get("last_reset_reason", ""),
                    "reset_now": bool(reset_reason and "Rung nhẹ" not in reset_reason and "Nghi rung" not in reset_reason and "Bắt đầu" not in reset_reason),
                    "status": "alert" if triggered else "watch" if inside else "detected",
                    "plate": chosen["plate"] if chosen else None,
                }
            )

        return {"tracks": tracks, "alerts": alerts, "closed": closed}
