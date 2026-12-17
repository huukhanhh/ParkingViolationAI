"""Violation event log, local evidence persistence, and deduplicated speech queue manager."""
from __future__ import annotations

import csv
import io
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.video_utils import VEHICLE_CLASS_VI, format_timestamp

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = WORKSPACE_ROOT / "local_data" / "runs"

UNCONFIRMED_PLATE_TEXT = "Chưa đọc được biển số trên camera"
NO_PLATE_NOTICE_TEXT = "Chưa đọc được biển số trên camera"
GENERIC_VIOLATION_SPEECH_TEXT = (
    "Phát hiện xe đỗ trong vùng cấm. Vui lòng di chuyển xe ngay."
)


@dataclass
class ViolationEvent:
    event_id: int
    track_id: int
    vehicle_class: str
    vehicle_class_vi: str
    zone: str
    created_at_s: float
    created_at_fmt: str
    last_seen_s: float
    dwell_s: float
    plate: str | None = None
    plate_display: str = UNCONFIRMED_PLATE_TEXT
    plate_status_notice: str = NO_PLATE_NOTICE_TEXT
    ocr_confidence: float | None = None
    status: str = "active"  # "active" | "closed"
    status_vi: str = "Đang vi phạm"
    announced: bool = False
    speech_mode: str = "none"  # "none" | "generic" | "plate"
    alert_text: str = ""
    speech_text: str = ""
    evidence_image_path: str = ""
    plate_image_path: str = ""
    closed_at_s: float | None = None


class RunEventManager:
    """Manages events, local evidence images, CSV export, and speech commands for a single video run.

    Contract with ParkingAI.process_frame():
    - All alerts (`phase="created"` and `phase="announce"`) and `closed` IDs inside a single
      process_frame result are processed first before deciding what speech to emit.
    - If `created` and `announce` arrive in the same frame for the same `event_id`, the plate-based
      `speech_text` from runtime takes priority (single utterance).
    - If `created` arrives without a confirmed plate (`announce` absent), emit the generic
      Vietnamese warning immediately while displaying the non-error plate recognition notice.
    - If `announce` arrives on a later frame after the generic warning already played, update
      the event's plate, alert_text, speech_text (for manual replay), and plate crop without
      repeating automatic speech (default: max 1 automatic speech per event_id per run).
    - When `event_id` appears in `closed`, close the event and emit a `cancel` command to drop
      queued or active speech for that event.
    """

    def __init__(
        self,
        *,
        video_name: str,
        zone_name: str,
        plate_profile: str,
        dwell_seconds: float,
        runs_root: Path | None = None,
        run_id: str | None = None,
    ):
        self.run_id = run_id or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.video_name = video_name
        self.zone_name = zone_name
        self.plate_profile = plate_profile
        self.dwell_seconds = float(dwell_seconds)

        base = Path(runs_root) if runs_root else RUNS_DIR
        self.run_dir = base / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.events: dict[int, ViolationEvent] = {}
        self.spoken_event_ids: set[int] = set()
        self.closed_event_ids: set[int] = set()
        self.speech_seq: int = 0

    def _save_image(self, filename: str, image_bgr: np.ndarray | None) -> str:
        if image_bgr is None or image_bgr.size == 0:
            return ""
        dest = self.run_dir / filename
        ok = cv2.imwrite(str(dest), image_bgr)
        return str(dest) if ok else ""

    def ingest_result(
        self,
        result: dict[str, Any],
        *,
        timestamp_s: float,
        annotated_frame_bgr: np.ndarray | None = None,
        raw_frame_bgr: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Process one ParkingAI.process_frame() output atomically before deciding audio output.

        Returns a list of new audio commands to forward to the browser speech controller:
        - {"seq": int, "action": "speak", "run_id": str, "event_id": int, "text": str, "mode": "plate"|"generic"}
        - {"seq": int, "action": "cancel", "run_id": str, "event_ids": list[int]}
        """
        audio_commands: list[dict[str, Any]] = []
        changed = False
        evidence_frame = annotated_frame_bgr if annotated_frame_bgr is not None else raw_frame_bgr

        # 1. Update dwell duration for active events from live tracks
        tracks_by_tid = {int(tr["track_id"]): tr for tr in result.get("tracks", [])}
        for ev in self.events.values():
            if ev.status == "active" and ev.track_id in tracks_by_tid:
                tr = tracks_by_tid[ev.track_id]
                if tr.get("inside"):
                    ev.dwell_s = max(ev.dwell_s, float(tr.get("elapsed_s", ev.dwell_s)))
                    ev.last_seen_s = float(timestamp_s)

        # 2. Group all alerts in this process_frame() result by event_id BEFORE emitting speech
        alerts_by_event: dict[int, dict[str, dict[str, Any]]] = {}
        event_order: list[int] = []
        for alert in result.get("alerts", []):
            phase = str(alert.get("phase", "")).strip()
            if phase not in ("created", "announce"):
                continue
            eid = int(alert["event_id"])
            if eid not in alerts_by_event:
                alerts_by_event[eid] = {}
                event_order.append(eid)
            alerts_by_event[eid][phase] = alert

        # 3. Apply state updates (created first, then announce) for every event in this frame
        for eid in event_order:
            phases = alerts_by_event[eid]
            created_alert = phases.get("created")
            announce_alert = phases.get("announce")

            if created_alert is not None:
                changed = True
                track_id = int(created_alert["track_id"])
                sec = float(created_alert.get("second", timestamp_s))
                elapsed_s = float(created_alert.get("elapsed_s", 0.0))
                zone = str(created_alert.get("zone", self.zone_name))
                vcls = str(created_alert.get("vehicle_class", "car"))
                vcls_vi = VEHICLE_CLASS_VI.get(vcls, vcls)
                plate = created_alert.get("plate") or None

                ev_path = self._save_image(f"evidence_ev{eid:03d}.jpg", evidence_frame)
                existing = self.events.get(eid)
                if existing is None:
                    self.events[eid] = ViolationEvent(
                        event_id=eid,
                        track_id=track_id,
                        vehicle_class=vcls,
                        vehicle_class_vi=vcls_vi,
                        zone=zone,
                        created_at_s=sec,
                        created_at_fmt=format_timestamp(sec),
                        last_seen_s=sec,
                        dwell_s=elapsed_s,
                        plate=plate,
                        plate_display=plate if plate else UNCONFIRMED_PLATE_TEXT,
                        plate_status_notice="" if plate else NO_PLATE_NOTICE_TEXT,
                        status="active",
                        status_vi="Đang cảnh báo (chưa xác nhận biển)" if not plate else "Đang vi phạm",
                        announced=False,
                        speech_mode="none",
                        alert_text=GENERIC_VIOLATION_SPEECH_TEXT,
                        speech_text=GENERIC_VIOLATION_SPEECH_TEXT,
                        evidence_image_path=ev_path,
                    )
                else:
                    existing.dwell_s = max(existing.dwell_s, elapsed_s)
                    existing.last_seen_s = sec
                    if plate and not existing.plate:
                        existing.plate = plate
                        existing.plate_display = plate
                        existing.plate_status_notice = ""
                    if ev_path and not existing.evidence_image_path:
                        existing.evidence_image_path = ev_path

            if announce_alert is not None:
                changed = True
                track_id = int(announce_alert["track_id"])
                sec = float(announce_alert.get("second", timestamp_s))
                elapsed_s = float(announce_alert.get("elapsed_s", 0.0))
                zone = str(announce_alert.get("zone", self.zone_name))
                vcls = str(announce_alert.get("vehicle_class", "car"))
                vcls_vi = VEHICLE_CLASS_VI.get(vcls, vcls)
                plate = announce_alert.get("plate") or None

                plate_img = announce_alert.get("plate_image")
                plate_path = self._save_image(f"plate_ev{eid:03d}.jpg", plate_img)
                ev_path = self._save_image(f"evidence_ev{eid:03d}_announced.jpg", evidence_frame)

                ev = self.events.get(eid)
                if ev is None:
                    ev = ViolationEvent(
                        event_id=eid,
                        track_id=track_id,
                        vehicle_class=vcls,
                        vehicle_class_vi=vcls_vi,
                        zone=zone,
                        created_at_s=sec,
                        created_at_fmt=format_timestamp(sec),
                        last_seen_s=sec,
                        dwell_s=elapsed_s,
                    )
                    self.events[eid] = ev

                ev.plate = plate
                ev.plate_display = plate if plate else UNCONFIRMED_PLATE_TEXT
                ev.plate_status_notice = "" if plate else NO_PLATE_NOTICE_TEXT
                ev.ocr_confidence = (
                    float(announce_alert["confidence"])
                    if announce_alert.get("confidence") is not None
                    else ev.ocr_confidence
                )
                ev.dwell_s = max(ev.dwell_s, elapsed_s)
                ev.last_seen_s = sec
                runtime_alert_text = str(announce_alert.get("alert_text", "")).strip()
                runtime_speech_text = str(announce_alert.get("speech_text", "")).strip()
                if runtime_alert_text:
                    ev.alert_text = runtime_alert_text
                if runtime_speech_text:
                    ev.speech_text = runtime_speech_text
                if plate_path:
                    ev.plate_image_path = plate_path
                if ev_path:
                    ev.evidence_image_path = ev_path
                if ev.status == "active":
                    if ev.speech_mode == "generic":
                        ev.status_vi = "Đang cảnh báo (đã cập nhật biển)"
                    else:
                        ev.status_vi = "Đang cảnh báo (đã xác nhận biển)"

        # 4. Handle closed event IDs BEFORE speech decision so closed events never trigger new speech
        closed_ids = [int(eid) for eid in result.get("closed", [])]
        if closed_ids:
            changed = True
            newly_closed: list[int] = []
            for eid in closed_ids:
                if eid not in self.closed_event_ids:
                    self.closed_event_ids.add(eid)
                    newly_closed.append(eid)
                ev = self.events.get(eid)
                if ev is not None and ev.status != "closed":
                    ev.status = "closed"
                    ev.status_vi = "Đã kết thúc (xe rời vùng)"
                    ev.closed_at_s = float(timestamp_s)
            if newly_closed:
                self.speech_seq += 1
                audio_commands.append(
                    {
                        "seq": self.speech_seq,
                        "action": "cancel",
                        "run_id": self.run_id,
                        "event_ids": newly_closed,
                    }
                )

        # 5. Decide automatic speech emission AFTER processing the whole frame
        for eid in event_order:
            if eid in self.closed_event_ids or eid in self.spoken_event_ids:
                continue
            ev = self.events.get(eid)
            if ev is None or ev.status != "active":
                continue

            phases = alerts_by_event[eid]
            announce_alert = phases.get("announce")
            created_alert = phases.get("created")

            # Priority 1: announce present in this same frame (with runtime speech_text)
            if announce_alert is not None and ev.speech_text:
                self.spoken_event_ids.add(eid)
                ev.announced = True
                ev.speech_mode = "plate"
                ev.status_vi = "Đang cảnh báo (đã xác nhận biển)"
                self.speech_seq += 1
                audio_commands.append(
                    {
                        "seq": self.speech_seq,
                        "action": "speak",
                        "run_id": self.run_id,
                        "event_id": eid,
                        "text": ev.speech_text,
                        "mode": "plate",
                    }
                )
            # Priority 2: created without confirmed plate -> play generic warning immediately
            elif created_alert is not None:
                self.spoken_event_ids.add(eid)
                ev.announced = True
                ev.speech_mode = "generic"
                ev.plate_status_notice = NO_PLATE_NOTICE_TEXT
                ev.alert_text = GENERIC_VIOLATION_SPEECH_TEXT
                ev.speech_text = GENERIC_VIOLATION_SPEECH_TEXT
                ev.status_vi = "Đang cảnh báo (chưa xác nhận biển)"
                self.speech_seq += 1
                audio_commands.append(
                    {
                        "seq": self.speech_seq,
                        "action": "speak",
                        "run_id": self.run_id,
                        "event_id": eid,
                        "text": GENERIC_VIOLATION_SPEECH_TEXT,
                        "mode": "generic",
                    }
                )

        if changed:
            self.persist_logs()
        return audio_commands

    def get_active_events(self) -> list[ViolationEvent]:
        return [
            ev
            for ev in sorted(self.events.values(), key=lambda e: e.event_id, reverse=True)
            if ev.status == "active"
        ]

    def get_all_events(self) -> list[ViolationEvent]:
        return sorted(self.events.values(), key=lambda e: e.event_id, reverse=True)

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ev in sorted(self.events.values(), key=lambda e: e.event_id):
            rows.append(
                {
                    "event_id": ev.event_id,
                    "thoi_diem_video": ev.created_at_fmt,
                    "giay_video": round(ev.created_at_s, 2),
                    "track_id": ev.track_id,
                    "loai_xe": ev.vehicle_class_vi,
                    "ten_vung": ev.zone,
                    "thoi_gian_dung_s": round(ev.dwell_s, 2),
                    "bien_so": ev.plate_display,
                    "trang_thai_bien_so": ev.plate_status_notice or "Đã xác nhận biển số",
                    "che_do_phat_am": (
                        "Có biển số"
                        if ev.speech_mode == "plate"
                        else "Cảnh báo chung"
                        if ev.speech_mode == "generic"
                        else "Chưa phát"
                    ),
                    "do_tin_cay_ocr": round(ev.ocr_confidence, 4) if ev.ocr_confidence is not None else "",
                    "trang_thai": ev.status_vi,
                    "noi_dung_canh_bao": ev.alert_text,
                    "anh_bang_chung": ev.evidence_image_path,
                    "anh_crop_bien": ev.plate_image_path,
                }
            )
        return rows

    def to_csv_bytes(self) -> bytes:
        """Export event log to UTF-8 with BOM CSV (opens cleanly in Excel on Windows)."""
        rows = self.to_rows()
        fieldnames = [
            "event_id",
            "thoi_diem_video",
            "giay_video",
            "track_id",
            "loai_xe",
            "ten_vung",
            "thoi_gian_dung_s",
            "bien_so",
            "trang_thai_bien_so",
            "che_do_phat_am",
            "do_tin_cay_ocr",
            "trang_thai",
            "noi_dung_canh_bao",
            "anh_bang_chung",
            "anh_crop_bien",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        return buf.getvalue().encode("utf-8-sig")

    def persist_logs(self) -> None:
        """Save events.csv and events.json locally inside local_data/runs/<run_id>/."""
        (self.run_dir / "events.csv").write_bytes(self.to_csv_bytes())
        summary = {
            "run_id": self.run_id,
            "video_name": self.video_name,
            "zone_name": self.zone_name,
            "plate_profile": self.plate_profile,
            "dwell_seconds": self.dwell_seconds,
            "event_count": len(self.events),
            "events": [asdict(ev) for ev in sorted(self.events.values(), key=lambda e: e.event_id)],
        }
        (self.run_dir / "events.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
