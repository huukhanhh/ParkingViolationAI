"""Comprehensive automated tests for ParkingAI Streamlit app, ParkingPipeline, and real StreetScene clip."""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluation_loader import load_all_evaluation_data
from src.event_manager import (
    GENERIC_VIOLATION_SPEECH_TEXT,
    NO_PLATE_NOTICE_TEXT,
    UNCONFIRMED_PLATE_TEXT,
    RunEventManager,
)
from src.parking_pipeline import ParkingPipeline
from src.polygon_utils import (
    collect_valid_zones,
    load_clip_config,
    map_ocr_label_to_profile,
    save_clip_config,
    validate_polygon,
)
from src.runtime_manager import (
    create_parkingai_engine,
    load_parkingai_module,
    validate_runtime_dir,
    validate_runtime_source,
)
from src.video_utils import annotate_runtime_frame, inspect_video

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = WORKSPACE_ROOT / "ParkingAI_ALPR_Runtime"
STREETSCENE_VIDEO = WORKSPACE_ROOT / "demo_videos" / "StreetScene_Test029_DoXeHangHai.mp4"
STREETSCENE_CFG = WORKSPACE_ROOT / "configs" / "clips" / "StreetScene_Test029_DoXeHangHai.json"


# =============================================================================
# 1. RUNTIME PACKAGE, ZIP EXTRACTION & MANIFEST VALIDATION
# =============================================================================


def test_real_runtime_dir_validation() -> None:
    assert RUNTIME_DIR.is_dir(), "Thư mục ParkingAI_ALPR_Runtime phải có mặt trong workspace."
    res = validate_runtime_dir(RUNTIME_DIR, verify_sha256=True)
    assert res.valid, f"Gói runtime lỗi: {res.errors}"
    assert res.schema_version == 1
    assert res.profile == "full"
    assert not res.is_smoke
    assert "international" in res.ocr_profiles
    assert "vietnam" in res.ocr_profiles
    assert res.missing_files == []
    assert all(res.sha256_checks.values()), f"SHA-256 mismatch: {res.sha256_checks}"


def test_zip_extraction_and_validation(tmp_path: Path) -> None:
    pkg = tmp_path / "ParkingAI_ALPR_Runtime"
    pkg.mkdir()
    manifest = {
        "schema": 1,
        "profile": "full",
        "assets": {
            "vehicle": "best_vehicle.pt",
            "plate": "plate_detector.pt",
            "ocr": "global_mobile_vit_v2_ocr.onnx",
        },
        "selected_ocr": "global",
        "ocr_profiles": {
            "international": {"file": "global_mobile_vit_v2_ocr.onnx", "model": "global"},
            "vietnam": {"file": "cct_s_v1_vn.onnx", "model": "cct"},
        },
        "plate_imgsz": 768,
        "thresholds": {"ocr": 0.7, "min_consistent_frames": 2},
    }
    (pkg / "runtime_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for fname in [
        "parkingai_alpr.py",
        "best_vehicle.pt",
        "plate_detector.pt",
        "global_mobile_vit_v2_ocr.onnx",
        "cct_s_v1_vn.onnx",
    ]:
        (pkg / fname).write_bytes(b"dummy")

    zip_path = tmp_path / "ParkingAI_ALPR_Runtime.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in pkg.rglob("*"):
            zf.write(f, f.relative_to(tmp_path))

    res = validate_runtime_source(zip_path)
    assert res.valid, res.errors
    assert res.profile == "full"
    assert not res.is_smoke


def test_smoke_missing_files_and_bad_schema_detection(tmp_path: Path) -> None:
    smoke_dir = tmp_path / "smoke_pkg"
    smoke_dir.mkdir()
    manifest = {
        "schema": 1,
        "profile": "smoke",
        "assets": {
            "vehicle": "best_vehicle.pt",
            "plate": "plate_detector.pt",
            "ocr": "global_mobile_vit_v2_ocr.onnx",
        },
        "ocr_profiles": {
            "international": {"file": "global_mobile_vit_v2_ocr.onnx", "model": "global"},
            "vietnam": {"file": "cct_s_v1_vn.onnx", "model": "cct"},
        },
    }
    (smoke_dir / "runtime_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for fname in [
        "parkingai_alpr.py",
        "best_vehicle.pt",
        "plate_detector.pt",
        "global_mobile_vit_v2_ocr.onnx",
        "cct_s_v1_vn.onnx",
    ]:
        (smoke_dir / fname).write_bytes(b"dummy")

    smoke_res = validate_runtime_dir(smoke_dir)
    assert smoke_res.valid
    assert smoke_res.is_smoke
    assert any("kiểm thử quy trình" in w for w in smoke_res.warnings)

    broken_dir = tmp_path / "broken_pkg"
    broken_dir.mkdir()
    bad_manifest = dict(manifest, schema=99)
    (broken_dir / "runtime_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    for fname in ["parkingai_alpr.py", "best_vehicle.pt", "plate_detector.pt", "global_mobile_vit_v2_ocr.onnx"]:
        (broken_dir / fname).write_bytes(b"")

    bad_res = validate_runtime_dir(broken_dir)
    assert not bad_res.valid
    assert "cct_s_v1_vn.onnx" in bad_res.missing_files
    assert any("schema" in e.lower() for e in bad_res.errors)


# =============================================================================
# 2. POLYGON VALIDATION, NORMALIZED [0,1], OCR PROFILE MAPPING & PER-CLIP CONFIG
# =============================================================================


def test_polygon_validation_and_clip_config(tmp_path: Path) -> None:
    assert not validate_polygon([(0.1, 0.1), (0.5, 0.5)])[0]
    assert not validate_polygon([(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)])[0]
    assert not validate_polygon([(0.1, 0.1), (0.8, 0.8), (0.8, 0.1), (0.1, 0.8)])[0]
    assert not validate_polygon([(0.1, 0.1), (1.2, 0.1), (0.5, 0.8)])[0]

    valid_poly = [(0.2, 0.3), (0.8, 0.3), (0.85, 0.9), (0.15, 0.9)]
    ok, msg, cleaned = validate_polygon(valid_poly)
    assert ok, msg
    assert len(cleaned) == 4

    assert map_ocr_label_to_profile("Quốc tế") == "international"
    assert map_ocr_label_to_profile("Việt Nam") == "vietnam"

    save_clip_config(
        "street_demo_eu.mp4",
        polygon=cleaned,
        zone_name="cấm đỗ cổng B",
        dwell_seconds=10.5,
        plate_profile="Việt Nam",
        config_dir=tmp_path,
    )
    loaded = load_clip_config("street_demo_eu.mp4", config_dir=tmp_path)
    assert loaded is not None
    assert loaded["zone_name"] == "cấm đỗ cổng B"
    assert loaded["dwell_seconds"] == 10.5
    assert loaded["plate_profile"] == "vietnam"
    assert loaded["polygon"] == cleaned


# =============================================================================
# 3. PARKING PIPELINE STATE MACHINE, JITTER RESILIENCE & AUDIO FALLBACK TESTS
# =============================================================================


class _FakeBoxes:
    def __init__(self, rows: list[tuple[int, int, tuple[float, float, float, float]]]):
        import torch

        if not rows:
            self.id = None
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.cls = torch.zeros((0,), dtype=torch.int64)
            self.conf = torch.zeros((0,), dtype=torch.float32)
        else:
            self.id = torch.tensor([r[0] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[1] for r in rows], dtype=torch.int64)
            self.xyxy = torch.tensor([r[2] for r in rows], dtype=torch.float32)
            self.conf = torch.tensor([0.85 for _ in rows], dtype=torch.float32)


class _FakeResult:
    def __init__(self, rows: list[tuple[int, int, tuple[float, float, float, float]]]):
        self.boxes = _FakeBoxes(rows)


class _ScriptedVehicleModel:
    names = {0: "car", 1: "motorcycle"}

    def __init__(self, script: list[list[tuple[int, int, tuple[float, float, float, float]]]]):
        self._script = script
        self._idx = 0

    def track(self, *args, **kwargs):
        rows = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        return [_FakeResult(rows)]


class _ScriptedPlateReader:
    def __init__(self, readings: list[dict | None]):
        self._readings = readings
        self._idx = 0

    def read(self, crop):
        if self._idx >= len(self._readings):
            return self._readings[-1] if self._readings else None
        r = self._readings[self._idx]
        self._idx += 1
        return r


def _build_scripted_pipeline(
    script: list[list[tuple[int, int, tuple[float, float, float, float]]]],
    plate_readings: list[dict | None],
    dwell_seconds: float = 8.0,
) -> ParkingPipeline:
    engine = object.__new__(ParkingPipeline)
    engine._rt_mod = load_parkingai_module(RUNTIME_DIR)
    engine.vehicle = _ScriptedVehicleModel(script)
    engine.reader = _ScriptedPlateReader(plate_readings)
    engine.ocr_min_confidence = 0.70
    engine.zone_name = "cấm đỗ A"
    engine.dwell = float(dwell_seconds)
    engine.device = "cpu"
    engine.size = 320
    engine.vehicle_conf = 0.18
    engine.timeout = 2.5
    engine.check_point_mode = "center"
    engine.drift_ratio = 0.12
    engine.min_drift_px = 12.0
    engine.depart_drift_ratio = 0.24
    engine.depart_iou_floor = 0.35
    engine.move_confirm_frames = 2
    engine.depart_confirm_frames = 3
    engine.max_frame_area_ratio = 0.55
    engine.polygon = np.asarray([(0.2, 0.3), (0.8, 0.3), (0.8, 0.9), (0.2, 0.9)], dtype=np.float32)
    engine.states = {}
    engine.serial = 0
    engine.time = None
    return engine


def test_scenario_1_pass_through_or_short_stop_is_silent(tmp_path: Path) -> None:
    """Vehicle passing through or stopping < 8s stays silent."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    moving_script = [[(1, 0, (100 + i * 45, 150, 180 + i * 45, 250))] for i in range(10)]
    engine_move = _build_scripted_pipeline(moving_script, [None], dwell_seconds=8.0)
    mgr_move = RunEventManager(
        video_name="pass.mp4", zone_name="cấm đỗ A", plate_profile="international",
        dwell_seconds=8.0, runs_root=tmp_path,
    )
    for t in range(10):
        res = engine_move.process_frame(frame, float(t))
        cmds = mgr_move.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        assert res["alerts"] == []
        assert cmds == []
    assert len(mgr_move.events) == 0

    # Stationary for 7.0s (< 8.0s), then leaves
    inside_box = (240, 150, 380, 260)
    outside_box = (20, 150, 100, 260)
    short_script = [[(2, 0, inside_box)] for _ in range(8)] + [[(2, 0, outside_box)]]
    engine_short = _build_scripted_pipeline(short_script, [None], dwell_seconds=8.0)
    mgr_short = RunEventManager(
        video_name="short.mp4", zone_name="cấm đỗ A", plate_profile="international",
        dwell_seconds=8.0, runs_root=tmp_path,
    )
    for t in range(9):
        res = engine_short.process_frame(frame, float(t))
        cmds = mgr_short.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        assert res["alerts"] == []
        assert cmds == []
    assert len(mgr_short.events) == 0


def test_scenario_vehicle_already_stationary_inside_from_frame_zero_with_jitter(tmp_path: Path) -> None:
    """Vehicle already parked inside zone at t=0.0s with mild bbox jitter starts counting at t=0 and alerts at t=8.0s."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Mild +/-6px jitter around stationary box (240, 150, 380, 260) from t=0..10s
    offsets = [(0, 0), (4, -3), (-5, 4), (6, 2), (-4, -5), (3, 3), (-6, 1), (5, -4), (0, 2), (-3, 4), (2, -2)]
    script = [[(5, 0, (240 + dx, 150 + dy, 380 + dx, 260 + dy))] for dx, dy in offsets]

    engine = _build_scripted_pipeline(script, [None], dwell_seconds=8.0)
    mgr = RunEventManager(
        video_name="already_parked.mp4", zone_name="cấm đỗ A", plate_profile="international",
        dwell_seconds=8.0, runs_root=tmp_path,
    )

    speak_cmds = []
    alert_time = None
    for t in range(len(offsets)):
        res = engine.process_frame(frame, float(t))
        tr = res["tracks"][0]
        assert tr["inside"] is True
        assert tr["still_since"] == 0.0
        assert tr["elapsed_s"] == pytest.approx(float(t), abs=1e-6)
        if t < 8:
            assert res["alerts"] == []
        else:
            if res["alerts"]:
                alert_time = t
        ann_dbg = annotate_runtime_frame(
            frame,
            polygon=[(0.2, 0.3), (0.8, 0.3), (0.8, 0.9), (0.2, 0.9)],
            zone_name="cấm đỗ A",
            tracks=res["tracks"],
            timestamp_s=float(t),
            dwell_threshold_s=8.0,
            plate_profile="international",
            debug_mode=True,
        )
        assert ann_dbg.shape == frame.shape
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=ann_dbg)
        speak_cmds.extend([c for c in cmds if c["action"] == "speak"])

    assert alert_time == 8
    assert len(speak_cmds) == 1
    assert speak_cmds[0]["text"] == "Phát hiện xe đỗ trong vùng cấm. Vui lòng di chuyển xe ngay."
    assert mgr.events[1].plate_display == "Chưa đọc được biển số trên camera"
    assert mgr.events[1].plate_status_notice == "Chưa đọc được biển số trên camera"


def test_scenario_3_created_and_announce_same_frame_speaks_plate_only(tmp_path: Path) -> None:
    """Both created and announce in the same process_frame -> prioritize plate speech ONLY."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    inside_box = (240, 150, 380, 260)
    script = [[(12, 0, inside_box)] for _ in range(10)]
    plate_crop = np.full((32, 100, 3), 210, dtype=np.uint8)
    consistent_read = {
        "plate": "EU51ABC",
        "confidence": 0.94,
        "plate_confidence": 0.91,
        "box": (10, 10, 110, 42),
        "image": plate_crop,
    }
    engine = _build_scripted_pipeline(script, [consistent_read] * 12, dwell_seconds=8.0)
    mgr = RunEventManager(
        video_name="eu_same_frame.mp4", zone_name="cấm đỗ A", plate_profile="international",
        dwell_seconds=8.0, runs_root=tmp_path,
    )

    speak_cmds = []
    saw_both = False
    for t in range(10):
        res = engine.process_frame(frame, float(t))
        if {a["phase"] for a in res["alerts"]} == {"created", "announce"}:
            saw_both = True
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        speak_cmds.extend([c for c in cmds if c["action"] == "speak"])

    assert saw_both
    assert len(speak_cmds) == 1
    assert speak_cmds[0]["mode"] == "plate"
    assert "E, U, năm, một, A, B, C" in speak_cmds[0]["text"]
    assert speak_cmds[0]["text"] != GENERIC_VIOLATION_SPEECH_TEXT
    assert mgr.events[1].plate == "EU51ABC"
    assert Path(mgr.events[1].plate_image_path).is_file()


def test_scenario_4_plate_confirmed_after_generic_updates_without_re_speaking(tmp_path: Path) -> None:
    """Generic warning played at 8s; OCR confirms plate later -> updates UI/log without re-speaking."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    inside_box = (240, 150, 380, 260)
    script = [[(15, 0, inside_box)] for _ in range(12)]
    plate_crop = np.full((32, 100, 3), 220, dtype=np.uint8)
    good_read = {
        "plate": "30A12345",
        "confidence": 0.92,
        "plate_confidence": 0.90,
        "box": (10, 10, 110, 42),
        "image": plate_crop,
    }
    readings = [None] * 9 + [good_read] * 5
    engine = _build_scripted_pipeline(script, readings, dwell_seconds=8.0)
    mgr = RunEventManager(
        video_name="late_plate.mp4", zone_name="cấm đỗ A", plate_profile="vietnam",
        dwell_seconds=8.0, runs_root=tmp_path,
    )

    speak_cmds = []
    created_t = announce_t = None
    for t in range(12):
        res = engine.process_frame(frame, float(t))
        for a in res["alerts"]:
            if a["phase"] == "created":
                created_t = t
            if a["phase"] == "announce":
                announce_t = t
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        speak_cmds.extend([c for c in cmds if c["action"] == "speak"])

    assert created_t == 8 and announce_t is not None and announce_t > created_t
    assert len(speak_cmds) == 1
    assert speak_cmds[0]["mode"] == "generic"
    assert speak_cmds[0]["text"] == GENERIC_VIOLATION_SPEECH_TEXT
    assert mgr.events[1].plate == "30A12345"
    assert mgr.events[1].plate_status_notice == ""
    assert Path(mgr.events[1].plate_image_path).is_file()

    # Duplicate ingestion / rerun must not re-speak
    dup = mgr.ingest_result(res, timestamp_s=12.0, annotated_frame_bgr=frame)
    assert [c for c in dup if c["action"] == "speak"] == []


def test_scenario_5_leave_zone_or_resume_moving_closes_alert_and_cancels_audio(tmp_path: Path) -> None:
    """When alerting vehicle moves away or leaves zone, alert closes, audio cancels, and counter resets."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    inside_box = (240, 150, 380, 260)
    outside_box = (20, 150, 100, 260)
    script = [[(20, 0, inside_box)] for _ in range(10)] + [[(20, 0, outside_box)]]

    engine = _build_scripted_pipeline(script, [None] * 12, dwell_seconds=8.0)
    mgr = RunEventManager(
        video_name="leave.mp4", zone_name="cấm đỗ A", plate_profile="international",
        dwell_seconds=8.0, runs_root=tmp_path,
    )

    speak_cmds = []
    cancel_cmds = []
    for t in range(11):
        res = engine.process_frame(frame, float(t))
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        speak_cmds.extend([c for c in cmds if c["action"] == "speak"])
        cancel_cmds.extend([c for c in cmds if c["action"] == "cancel"])

    assert len(speak_cmds) == 1
    assert len(cancel_cmds) == 1
    assert 1 in cancel_cmds[0]["event_ids"]
    assert mgr.events[1].status == "closed"
    assert mgr.get_active_events() == []


def test_coordinate_consistency_across_video_resize(tmp_path: Path) -> None:
    """Normalized polygon & check point stay consistent if frames are resized (e.g. 640x360 vs 1280x720)."""
    poly = [(0.2, 0.3), (0.8, 0.3), (0.8, 0.9), (0.2, 0.9)]
    # Box at exact same normalized coords [0.4..0.6, 0.5..0.7] in two different resolutions
    for w, h in [(640, 360), (1280, 720)]:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        box = (int(0.4 * w), int(0.5 * h), int(0.6 * w), int(0.7 * h))
        engine = _build_scripted_pipeline([[(1, 0, box)]], [None], dwell_seconds=8.0)
        engine.polygon = np.asarray(poly, dtype=np.float32)
        res = engine.process_frame(frame, 0.0)
        tr = res["tracks"][0]
        assert tr["inside"] is True
        assert tr["check_point"] == pytest.approx((0.5 * w, 0.6 * h), abs=1.5)


# =============================================================================
# 4. REAL VIDEO INTEGRATION TEST: StreetScene_Test029_DoXeHangHai.mp4
# =============================================================================


@pytest.mark.skipif(not STREETSCENE_VIDEO.is_file(), reason="Không có clip StreetScene_Test029_DoXeHangHai.mp4")
def test_real_streetscene_double_parked_pickup_alerts_and_no_curbside_fp(tmp_path: Path) -> None:
    """Real video test (00:00..00:22): black pickup truck alerts around 00:11-00:12, stays alerting at 00:20, 0 curbside FP."""
    cfg = json.loads(STREETSCENE_CFG.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(STREETSCENE_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)

    engine = create_parkingai_engine(
        RUNTIME_DIR,
        polygon=cfg["polygon"],
        zone_name=cfg["zone_name"],
        dwell_seconds=8.0,
        plate_profile="international",
        device="cpu",
        vehicle_imgsz=320,
        vehicle_conf=0.18,
        track_timeout=2.5,
        check_point_mode="center",
    )
    mgr = RunEventManager(
        video_name=STREETSCENE_VIDEO.name,
        zone_name=cfg["zone_name"],
        plate_profile="international",
        dwell_seconds=8.0,
        runs_root=tmp_path,
    )

    speak_cmds = []
    frame_idx = 0
    alert_active_at_20s = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = frame_idx / fps
        if t > 21.5:
            break
        res = engine.process_frame(frame, t)
        cmds = mgr.ingest_result(res, timestamp_s=t, annotated_frame_bgr=frame)
        speak_cmds.extend([c for c in cmds if c["action"] == "speak"])
        if 19.8 <= t <= 20.3:
            if any(tr["status"] == "alert" for tr in res["tracks"]):
                alert_active_at_20s = True
        frame_idx += 1
    cap.release()

    # Exactly ONE violation event (the double-parked black pickup truck), ZERO curbside/passing false positives!
    assert len(mgr.events) == 1
    ev = mgr.events[1]
    assert 9.5 <= ev.created_at_s <= 13.5, f"Mốc cảnh báo ngoài khoảng kỳ vọng: {ev.created_at_s:.2f}s"
    assert alert_active_at_20s, "Xe bán tải vẫn đang đứng tại 00:20 nên phải giữ trạng thái alert."
    assert len(speak_cmds) == 1
    assert speak_cmds[0]["text"] == GENERIC_VIOLATION_SPEECH_TEXT
    assert ev.plate_display == UNCONFIRMED_PLATE_TEXT


# =============================================================================
# 5. REAL WEIGHTS BOTH OCR PROFILES, MP4 DECODE & EVALUATION CSV TESTS
# =============================================================================


def test_real_weights_both_ocr_profiles_and_mp4_decode(tmp_path: Path) -> None:
    poly = [(0.2, 0.3), (0.8, 0.3), (0.8, 0.9), (0.2, 0.9)]
    valid_mp4 = tmp_path / "synthetic_test.mp4"
    writer = cv2.VideoWriter(str(valid_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for i in range(4):
        writer.write(np.full((360, 640, 3), 60 + i * 5, dtype=np.uint8))
    writer.release()

    info = inspect_video(valid_mp4)
    assert info.ok, info.error

    bad_mp4 = tmp_path / "corrupted.mp4"
    bad_mp4.write_bytes(b"not a real mp4 file")
    assert not inspect_video(bad_mp4).ok

    cap = cv2.VideoCapture(str(valid_mp4))
    _, f0 = cap.read()
    _, f1 = cap.read()
    cap.release()

    for prof in ("international", "vietnam"):
        eng = create_parkingai_engine(
            RUNTIME_DIR,
            polygon=poly,
            zone_name="cấm đỗ A",
            dwell_seconds=8.0,
            plate_profile=prof,
            device="cpu",
            vehicle_imgsz=320,
        )
        assert set(eng.process_frame(f0, 0.0).keys()) == {"tracks", "alerts", "closed"}
        assert set(eng.process_frame(f1, 0.1).keys()) == {"tracks", "alerts", "closed"}


def test_evaluation_csvs_from_real_package() -> None:
    data = load_all_evaluation_data(RUNTIME_DIR)
    assert data["vehicle_by_source"].ok and len(data["vehicle_by_source"].df) == 6
    assert data["vehicle_per_class"].ok and set(data["vehicle_per_class"].df["class"]) == {"car", "motorcycle"}
    assert data["training_log"].ok and len(data["training_log"].df) == 50
    assert data["plate_metrics"].ok and data["plate_by_region"].ok and len(data["plate_by_region"].df) == 12
    assert data["ocr_test_by_region"].ok and data["ocr_val_by_region"].ok and len(data["ocr_test_by_region"].df) == 12
    assert data["international_scene_ocr"].ok and set(data["international_scene_ocr"].df["region"]) == {"Brazil", "EU", "US"}


def test_evaluation_missing_csv_and_missing_column_graceful(tmp_path: Path) -> None:
    (tmp_path / "alpr").mkdir()
    (tmp_path / "alpr" / "ocr_test_by_region.csv").write_text(
        "model,region,crop_count,exact_match,cer\nglobal,EU,19,0.89,0.01\n",
        encoding="utf-8",
    )
    data = load_all_evaluation_data(tmp_path)
    assert not data["vehicle_by_source"].exists
    assert "coverage" in data["ocr_test_by_region"].missing_columns


def test_multi_zone_config_save_load_and_legacy_compat(tmp_path: Path) -> None:
    """Several zones round-trip through the clip config; old single-zone files still load."""
    zone_a = [(0.05, 0.3), (0.35, 0.3), (0.35, 0.9), (0.05, 0.9)]
    zone_b = [(0.65, 0.3), (0.95, 0.3), (0.95, 0.9), (0.65, 0.9)]
    save_clip_config(
        "multi.mp4",
        zones=[
            {"name": "cấm đỗ A", "polygon": zone_a},
            {"name": "cổng B", "polygon": zone_b},
        ],
        dwell_seconds=6.0,
        plate_profile="Quốc tế",
        config_dir=tmp_path,
    )
    loaded = load_clip_config("multi.mp4", config_dir=tmp_path)
    assert loaded is not None
    assert [z["name"] for z in loaded["zones"]] == ["cấm đỗ A", "cổng B"]
    assert loaded["zones"][1]["polygon"] == [tuple(p) for p in zone_b]
    # Legacy keys mirror the first zone
    assert loaded["zone_name"] == "cấm đỗ A"
    assert loaded["polygon"] == [tuple(p) for p in zone_a]

    # A saved zone that is invalid (< 3 vertices) must be rejected, and empty zones are ignored on collect
    with pytest.raises(ValueError):
        save_clip_config(
            "bad.mp4",
            zones=[{"name": "x", "polygon": [(0.1, 0.1), (0.2, 0.2)]}],
            dwell_seconds=8.0,
            plate_profile="Quốc tế",
            config_dir=tmp_path,
        )
    assert len(collect_valid_zones([{"name": "A", "polygon": zone_a}, {"name": "B", "polygon": []}])) == 1

    # Old single-zone file (no "zones" key) loads as one zone
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "video_name": "legacy.mp4",
                "zone_name": "vùng cũ",
                "dwell_seconds": 8.0,
                "plate_profile": "international",
                "polygon": [list(p) for p in zone_a],
            }
        ),
        encoding="utf-8",
    )
    old = load_clip_config("legacy.mp4", config_dir=tmp_path)
    assert old is not None and len(old["zones"]) == 1 and old["zones"][0]["name"] == "vùng cũ"


def _two_zone_pipeline(script, dwell_seconds=4.0) -> ParkingPipeline:
    engine = _build_scripted_pipeline(script, [None] * 40, dwell_seconds=dwell_seconds)
    engine.zones = [
        {"name": "cấm đỗ A", "polygon": np.asarray([(0.05, 0.3), (0.35, 0.3), (0.35, 0.9), (0.05, 0.9)], dtype=np.float32)},
        {"name": "cấm đỗ B", "polygon": np.asarray([(0.65, 0.3), (0.95, 0.3), (0.95, 0.9), (0.65, 0.9)], dtype=np.float32)},
    ]
    return engine


def test_multi_zone_each_zone_alerts_with_its_own_name(tmp_path: Path) -> None:
    """Two vehicles parked in two different zones -> two events, each carrying its own zone name."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    box_a = (70, 120, 190, 230)    # center (130, 175) -> inside zone A
    box_b = (450, 120, 570, 230)   # center (510, 175) -> inside zone B
    box_out = (260, 120, 380, 230)  # center (320, 175) -> outside both zones
    script = [[(1, 0, box_a), (2, 0, box_b), (3, 0, box_out)] for _ in range(8)]
    engine = _two_zone_pipeline(script)
    mgr = RunEventManager(
        video_name="two_zones.mp4", zone_name="cấm đỗ A, cấm đỗ B", plate_profile="international",
        dwell_seconds=4.0, runs_root=tmp_path,
    )

    speak_cmds = []
    for t in range(8):
        res = engine.process_frame(frame, float(t))
        ann = annotate_runtime_frame(
            frame,
            polygon=[(0.05, 0.3), (0.35, 0.3), (0.35, 0.9), (0.05, 0.9)],
            zone_name="cấm đỗ A",
            zones=[
                {"name": "cấm đỗ A", "polygon": [(0.05, 0.3), (0.35, 0.3), (0.35, 0.9), (0.05, 0.9)]},
                {"name": "cấm đỗ B", "polygon": [(0.65, 0.3), (0.95, 0.3), (0.95, 0.9), (0.65, 0.9)]},
            ],
            tracks=res["tracks"],
            timestamp_s=float(t),
            dwell_threshold_s=4.0,
            plate_profile="international",
            debug_mode=True,
        )
        assert ann.shape == frame.shape
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=ann)
        speak_cmds.extend(c for c in cmds if c["action"] == "speak")
        by_tid = {tr["track_id"]: tr for tr in res["tracks"]}
        assert by_tid[1]["zone"] == "cấm đỗ A" and by_tid[1]["inside"]
        assert by_tid[2]["zone"] == "cấm đỗ B" and by_tid[2]["inside"]
        assert not by_tid[3]["inside"] and by_tid[3]["zone"] == ""

    assert len(mgr.events) == 2  # the vehicle outside both zones never triggers
    zones_by_track = {ev.track_id: ev.zone for ev in mgr.events.values()}
    assert zones_by_track == {1: "cấm đỗ A", 2: "cấm đỗ B"}
    assert len(speak_cmds) == 2
    assert len({c["event_id"] for c in speak_cmds}) == 2


def test_multi_zone_vehicle_moving_between_zones_closes_and_restarts_counter(tmp_path: Path) -> None:
    """A vehicle that jumps from zone A to zone B ends zone A's alert and restarts counting in zone B."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    box_a = (70, 120, 190, 230)
    box_b = (450, 120, 570, 230)
    script = [[(7, 0, box_a)] for _ in range(6)] + [[(7, 0, box_b)] for _ in range(6)]
    engine = _two_zone_pipeline(script)
    mgr = RunEventManager(
        video_name="move_zones.mp4", zone_name="cấm đỗ A, cấm đỗ B", plate_profile="international",
        dwell_seconds=4.0, runs_root=tmp_path,
    )
    cancel_cmds = []
    for t in range(12):
        res = engine.process_frame(frame, float(t))
        cmds = mgr.ingest_result(res, timestamp_s=float(t), annotated_frame_bgr=frame)
        cancel_cmds.extend(c for c in cmds if c["action"] == "cancel")

    assert len(mgr.events) == 2
    assert mgr.events[1].zone == "cấm đỗ A" and mgr.events[1].status == "closed"
    assert mgr.events[2].zone == "cấm đỗ B" and mgr.events[2].created_at_s == pytest.approx(10.0)
    assert any(1 in c["event_ids"] for c in cancel_cmds)


def test_vietnamese_tts_bundled_offline_audio() -> None:
    """Verify bundled offline Vietnamese MP3 assets load without network."""
    from src.tts_engine import (
        GENERIC_ALERT_TEXT,
        TEST_VOICE_TEXT,
        get_vietnamese_mp3_bytes,
        synthesize_vietnamese_audio_data_url,
    )

    test_mp3 = get_vietnamese_mp3_bytes(TEST_VOICE_TEXT, allow_network=False)
    generic_mp3 = get_vietnamese_mp3_bytes(GENERIC_ALERT_TEXT, allow_network=False)
    assert test_mp3 is not None and len(test_mp3) > 1000
    assert generic_mp3 is not None and len(generic_mp3) > 1000

    uri = synthesize_vietnamese_audio_data_url(GENERIC_ALERT_TEXT, allow_network=False)
    assert uri is not None and uri.startswith("data:audio/mpeg;base64,")


def test_streamlit_demo_add_and_delete_zone_buttons() -> None:
    """The zone manager adds a second zone (named B), selects it, and can delete it again."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(WORKSPACE_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    if "demo_zones" not in at.session_state or not at.session_state["demo_video_path"]:
        pytest.skip("Cần clip trong demo_videos/ để hiển thị khu vực vẽ vùng.")

    add_btn = next(b for b in at.button if b.label == "Thêm vùng")
    add_btn.click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["demo_zones"]) == 2
    assert at.session_state["demo_active_zone"] == 1
    assert at.session_state["demo_zone_name"] == "cấm đỗ B"

    del_btn = next(b for b in at.button if b.label == "Xóa vùng này")
    del_btn.click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["demo_zones"]) == 1
    assert at.session_state["demo_active_zone"] == 0


def test_streamlit_app_renders_demo_and_evaluation_pages() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(WORKSPACE_ROOT / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception, f"Demo page error: {at.exception}"

    at.sidebar.radio[0].set_value("📊 Đánh giá Mô hình").run()
    assert not at.exception, f"Evaluation page error: {at.exception}"
