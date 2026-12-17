"""Page 1: Card-based Video Demo, Polygon Editor, Live Tracking/ALPR & Audio Alerts."""
from __future__ import annotations

import html as html_lib
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from components.audio_player import (
    dispatch_audio_commands,
    render_audio_enable_control,
    render_replay_speech_button,
)
from components.polygon_canvas import polygon_canvas
from src.event_manager import (
    NO_PLATE_NOTICE_TEXT,
    UNCONFIRMED_PLATE_TEXT,
    RunEventManager,
    ViolationEvent,
)
from src.parking_pipeline import CHECK_POINT_MODES
from src.polygon_utils import (
    OCR_LABEL_TO_PROFILE,
    PROFILE_TO_OCR_LABEL,
    load_clip_config,
    save_clip_config,
    validate_polygon,
    collect_valid_zones,
    default_zone_name,
    MAX_ZONES,
)
from src.runtime_manager import RuntimeValidationResult, create_parkingai_engine
from src.video_utils import (
    VEHICLE_CLASS_VI,
    annotate_runtime_frame,
    discover_demo_videos,
    draw_zone_preview,
    draw_zones_preview,    encode_frame_jpeg_b64,
    format_timestamp,
    inspect_video,
    read_video_frame,
    save_uploaded_video,
)
from ui.styles import render_stepper

DEFAULT_PRESET_POLYGON = [
    (0.20, 0.42),
    (0.80, 0.42),
    (0.88, 0.90),
    (0.12, 0.90),
]


def _init_demo_state() -> None:
    defaults: dict[str, Any] = {
        "demo_video_path": None,
        "demo_video_name": None,
        "demo_preview_frame_idx": 0,
        "demo_polygon": [],
        "demo_poly_revision": 1,
        "demo_poly_last_seq": -1,
        "demo_zone_name": "cấm đỗ A",
        "demo_zones": [{"name": "cấm đỗ A", "polygon": []}],
        "demo_active_zone": 0,
        "demo_zone_select": 0,
        "demo_dwell_seconds": 8.0,
        "demo_ocr_label": "Quốc tế",
        "demo_run_status": "idle",  # idle | running | paused | stopped | finished
        "demo_engine": None,
        "demo_event_manager": None,
        "demo_next_frame_idx": 0,
        "demo_last_timestamp": -1.0,
        "demo_last_frame_rgb": None,
        "demo_last_tracks": [],
        "demo_audio_nonce": 0,
        "demo_pending_audio_cmds": [],
        "demo_run_error": "",
        "demo_frames_processed": 0,
        "demo_debug_mode": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _sync_active_to_zones() -> None:
    """Write the working polygon/name (edited on the canvas) back into the active zone entry."""
    zones = st.session_state["demo_zones"]
    active = min(int(st.session_state["demo_active_zone"]), len(zones) - 1)
    st.session_state["demo_active_zone"] = active
    zones[active] = {
        "name": st.session_state["demo_zone_name"],
        "polygon": list(st.session_state["demo_polygon"]),
    }


def _load_active_zone(index: int) -> None:
    """Make zone `index` the one being edited on the canvas."""
    zones = st.session_state["demo_zones"]
    index = max(0, min(int(index), len(zones) - 1))
    st.session_state["demo_active_zone"] = index
    st.session_state["demo_zone_select"] = index
    st.session_state["demo_polygon"] = list(zones[index]["polygon"])
    st.session_state["demo_zone_name"] = zones[index]["name"] or default_zone_name(index)
    st.session_state["demo_poly_revision"] += 1
    st.session_state["demo_poly_last_seq"] = -1


def _apply_zones(zones: list[dict[str, Any]] | None) -> None:
    """Replace all zones (e.g. when loading a clip config) and edit the first one."""
    cleaned = [
        {"name": str(z.get("name", "")) or default_zone_name(i), "polygon": list(z.get("polygon", []))}
        for i, z in enumerate(zones or [])
    ]
    st.session_state["demo_zones"] = cleaned or [{"name": default_zone_name(0), "polygon": []}]
    _load_active_zone(0)


def _cb_select_zone() -> None:
    _sync_active_to_zones()
    _load_active_zone(int(st.session_state["demo_zone_select"]))


def _cb_add_zone() -> None:
    _sync_active_to_zones()
    zones = st.session_state["demo_zones"]
    if len(zones) >= MAX_ZONES:
        return
    zones.append({"name": default_zone_name(len(zones)), "polygon": []})
    _load_active_zone(len(zones) - 1)


def _cb_delete_zone() -> None:
    _sync_active_to_zones()
    zones = st.session_state["demo_zones"]
    active = int(st.session_state["demo_active_zone"])
    if len(zones) <= 1:
        zones[0] = {"name": default_zone_name(0), "polygon": []}
        _load_active_zone(0)
        return
    zones.pop(active)
    _load_active_zone(min(active, len(zones) - 1))


def _reset_run_state(*, keep_polygon: bool = True, queue_audio_reset: bool = True) -> None:
    """Reset tracker, frame counters, event manager, and browser audio queue for a fresh session."""
    st.session_state["demo_run_status"] = "idle"
    st.session_state["demo_engine"] = None
    st.session_state["demo_next_frame_idx"] = 0
    st.session_state["demo_last_timestamp"] = -1.0
    st.session_state["demo_last_frame_rgb"] = None
    st.session_state["demo_last_tracks"] = []
    st.session_state["demo_run_error"] = ""
    st.session_state["demo_frames_processed"] = 0

    video_name = st.session_state.get("demo_video_name") or "unselected"
    profile = OCR_LABEL_TO_PROFILE.get(st.session_state.get("demo_ocr_label", "Quốc tế"), "international")
    mgr = RunEventManager(
        video_name=video_name,
        zone_name=", ".join(
            z["name"] for z in st.session_state.get("demo_zones", []) if z.get("polygon")
        )
        or st.session_state.get("demo_zone_name", "cấm đỗ A"),
        plate_profile=profile,
        dwell_seconds=float(st.session_state.get("demo_dwell_seconds", 8.0)),
    )
    st.session_state["demo_event_manager"] = mgr

    if queue_audio_reset:
        st.session_state["demo_audio_nonce"] += 1
        st.session_state["demo_pending_audio_cmds"] = [
            {"action": "reset", "run_id": mgr.run_id}
        ]
    if not keep_polygon:
        st.session_state["demo_polygon"] = []
        st.session_state["demo_poly_revision"] += 1


def _switch_video(video_path: Path) -> None:
    """Switch active clip, create a fresh session, and auto-load saved per-clip config if any."""
    resolved = str(video_path.resolve())
    if st.session_state.get("demo_video_path") == resolved:
        return

    st.session_state["demo_video_path"] = resolved
    st.session_state["demo_video_name"] = video_path.name
    st.session_state["demo_preview_frame_idx"] = 0

    saved = load_clip_config(video_path.name)
    if saved:
        _apply_zones(saved.get("zones"))
        st.session_state["demo_dwell_seconds"] = float(saved.get("dwell_seconds", 8.0))
        st.session_state["demo_ocr_label"] = PROFILE_TO_OCR_LABEL.get(
            saved.get("plate_profile", "international"),
            "Quốc tế",
        )
    else:
        _apply_zones(None)
        st.session_state["demo_dwell_seconds"] = 8.0
        st.session_state["demo_ocr_label"] = "Quốc tế"

    st.session_state["demo_poly_revision"] += 1
    st.session_state["demo_poly_last_seq"] = -1
    _reset_run_state(keep_polygon=True, queue_audio_reset=True)


def _render_active_alerts_block(
    container: Any,
    active_events: list[ViolationEvent],
    *,
    interactive_replay: bool,
) -> None:
    with container.container():
        if not active_events:
            st.caption("Không có cảnh báo vi phạm nào đang mở trong vùng cấm.")
            return
        for ev in active_events:
            plate_txt = html_lib.escape(ev.plate if ev.plate else UNCONFIRMED_PLATE_TEXT)
            msg = html_lib.escape(ev.alert_text or "")
            notice_html = ""
            if not ev.plate:
                notice_text = html_lib.escape(ev.plate_status_notice or NO_PLATE_NOTICE_TEXT)
                notice_html = f'<div class="plate-notice">ℹ {notice_text}</div>'

            st.html(
                f"""
                <div class="alert-banner">
                  <div class="alert-banner-title">CẢNH BÁO SỰ KIỆN #{ev.event_id} · Track ID #{ev.track_id} ({html_lib.escape(ev.vehicle_class_vi)})</div>
                  <div class="alert-banner-msg">{msg}</div>
                  <div class="alert-banner-meta">
                    Biển số: <b>{plate_txt}</b> · Dừng: <b>{ev.dwell_s:.1f}s</b> · Thời điểm: <b>{ev.created_at_fmt}</b>
                  </div>
                  {notice_html}
                </div>
                """
            )
            if interactive_replay and ev.speech_text:
                render_replay_speech_button(
                    ev.speech_text,
                    button_label=f"🔊 Đọc lại cảnh báo (Sự kiện #{ev.event_id})",
                )


def _render_tracks_summary(
    container: Any,
    tracks: list[dict[str, Any]],
    dwell_threshold: float,
    *,
    debug_mode: bool = False,
) -> None:
    with container.container():
        if not tracks:
            st.caption("Chưa phát hiện phương tiện nào ở khung hình hiện tại.")
            return
        rows = []
        for tr in tracks:
            status_map = {
                "detected": "Ngoài vùng",
                "watch": "Đang dừng",
                "alert": "Vi phạm",
            }
            row: dict[str, Any] = {
                "ID": f"#{tr['track_id']}",
                "Loại xe": VEHICLE_CLASS_VI.get(tr["vehicle_class"], tr["vehicle_class"]),
                "Trạng thái": status_map.get(tr["status"], tr["status"]),
                "Vùng": tr.get("zone") or "—",
                "Đứng yên": f"{float(tr['elapsed_s']):.1f}/{dwell_threshold:.0f}s"
                if tr["inside"]
                else "0.0s",
                "Biển số": tr["plate"] if tr["plate"] else UNCONFIRMED_PLATE_TEXT,
            }
            if debug_mode:
                cp = tr.get("check_point")
                row["Trong vùng"] = "Có" if tr.get("inside") else "Không"
                row["Điểm (x, y)"] = f"({cp[0]:.0f}, {cp[1]:.0f})" if cp else "—"
                row["Dịch (px)"] = f"{tr.get('drift_px', 0.0):.0f}/{tr.get('max_drift_px', 0.0):.0f}"
                row["IoU"] = f"{tr.get('anchor_iou', 1.0):.2f}"
                row["Lý do reset"] = tr.get("reset_reason", "")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=230)


def _render_event_log_card(mgr: RunEventManager) -> None:
    events = mgr.get_all_events()
    active_cnt = sum(1 for e in events if e.status == "active")
    confirmed_cnt = sum(1 for e in events if e.plate)
    unconfirmed_cnt = len(events) - confirmed_cnt

    with st.container(border=True):
        h_left, h_right = st.columns([3, 1], vertical_alignment="center")
        with h_left:
            st.markdown("#### :material/receipt_long: Bước 5 · Nhật ký sự kiện vi phạm & Bằng chứng")
            st.caption(f"Lưu cục bộ tại `{mgr.run_dir}` (gồm `events.csv`, `events.json`, ảnh bằng chứng và ảnh crop biển).")
        with h_right:
            if events:
                st.download_button(
                    "Tải nhật ký CSV",
                    icon=":material/download:",
                    data=mgr.to_csv_bytes(),
                    file_name=f"parkingai_events_{mgr.run_id}.csv",
                    mime="text/csv",
                    width="stretch",
                    key=f"dl_csv_{mgr.run_id}_{len(events)}",
                )

        # 4 equal-height bordered KPI tiles
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tổng sự kiện", len(events), border=True, height="stretch")
        k2.metric("Đang vi phạm", active_cnt, border=True, height="stretch")
        k3.metric("Đã xác nhận biển số", confirmed_cnt, border=True, height="stretch")
        k4.metric("Chưa xác nhận biển số", unconfirmed_cnt, border=True, height="stretch")

        if not events:
            st.caption("Chưa có sự kiện vi phạm nào được ghi nhận trong lượt chạy này.")
            return

        table_rows = [
            {
                "Sự kiện": f"#{e.event_id}",
                "Thời điểm": e.created_at_fmt,
                "Track ID": f"#{e.track_id}",
                "Loại xe": e.vehicle_class_vi,
                "Tên vùng": e.zone,
                "Thời gian dừng (s)": round(e.dwell_s, 1),
                "Biển số": e.plate_display,
                "Phát âm": (
                    "Có biển số"
                    if e.speech_mode == "plate"
                    else "Cảnh báo chung"
                    if e.speech_mode == "generic"
                    else "Chưa phát"
                ),
                "Trạng thái": e.status_vi,
            }
            for e in events
        ]
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        st.markdown("##### Chi tiết từng sự kiện & ảnh bằng chứng")
        for ev in events:
            badge_color = "red" if ev.status == "active" else "green"
            header = (
                f"Sự kiện #{ev.event_id} · Track ID #{ev.track_id} ({ev.vehicle_class_vi}) "
                f"· Biển: {ev.plate_display} · Dừng {ev.dwell_s:.1f}s · {ev.status_vi}"
            )
            with st.expander(
                header,
                icon=":material/warning:" if ev.status == "active" else ":material/check_circle:",
                expanded=(ev.status == "active" or ev.event_id == events[0].event_id),
            ):
                col_info, col_plate, col_ev = st.columns([1.35, 1.0, 1.55], gap="medium")
                with col_info:
                    with st.container(border=True, height="stretch"):
                        st.badge(ev.status_vi, color=badge_color)
                        st.markdown(f"- **Thời điểm video:** `{ev.created_at_fmt}` (`{ev.created_at_s:.2f}s`)")
                        st.markdown(f"- **Track ID:** `#{ev.track_id}` · **Loại xe:** `{ev.vehicle_class_vi}`")
                        st.markdown(f"- **Tên vùng:** `{ev.zone}` · **Thời gian dừng:** `{ev.dwell_s:.1f}s`")
                        st.markdown(f"- **Biển số:** `{ev.plate_display}`")
                        if ev.ocr_confidence is not None:
                            st.markdown(f"- **Độ tin cậy OCR:** `{ev.ocr_confidence * 100:.1f}%`")
                        if not ev.plate:
                            st.info(ev.plate_status_notice or NO_PLATE_NOTICE_TEXT, icon=":material/info:")
                        if ev.alert_text:
                            st.warning(ev.alert_text, icon=":material/campaign:")
                        if ev.speech_text:
                            render_replay_speech_button(
                                ev.speech_text,
                                button_label=f"🔊 Đọc lại cảnh báo (Sự kiện #{ev.event_id})",
                            )
                with col_plate:
                    with st.container(border=True, height="stretch"):
                        st.markdown("**Ảnh crop biển số**")
                        if ev.plate_image_path and Path(ev.plate_image_path).is_file():
                            plate_bgr = cv2.imread(ev.plate_image_path)
                            if plate_bgr is not None:
                                st.image(
                                    cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB),
                                    caption=f"Biển xác nhận: {ev.plate_display}",
                                    width="stretch",
                                )
                        else:
                            st.caption(NO_PLATE_NOTICE_TEXT)
                with col_ev:
                    with st.container(border=True, height="stretch"):
                        st.markdown("**Ảnh bằng chứng khung hình**")
                        if ev.evidence_image_path and Path(ev.evidence_image_path).is_file():
                            ev_bgr = cv2.imread(ev.evidence_image_path)
                            if ev_bgr is not None:
                                st.image(
                                    cv2.cvtColor(ev_bgr, cv2.COLOR_BGR2RGB),
                                    caption=f"Khung hình tại {ev.created_at_fmt}",
                                    width="stretch",
                                )
                        else:
                            st.caption("Chưa có ảnh bằng chứng.")


def render_demo_page(runtime_status: RuntimeValidationResult, hw_info: dict[str, Any]) -> None:
    _init_demo_state()
    _sync_active_to_zones()

    if st.session_state["demo_event_manager"] is None:
        _reset_run_state(keep_polygon=True, queue_audio_reset=False)

    # Flush any pending audio reset/cancel commands queued by callbacks
    pending_cmds = st.session_state.get("demo_pending_audio_cmds") or []
    if pending_cmds:
        dispatch_audio_commands(pending_cmds, nonce=st.session_state["demo_audio_nonce"])
        st.session_state["demo_pending_audio_cmds"] = []

    has_video = bool(st.session_state.get("demo_video_path"))
    poly_ok, poly_msg, clean_polygon = validate_polygon(st.session_state.get("demo_polygon", []))
    any_zone_ok = bool(collect_valid_zones(st.session_state["demo_zones"]))
    mgr: RunEventManager = st.session_state["demo_event_manager"]
    has_run = st.session_state["demo_frames_processed"] > 0
    has_events = len(mgr.events) > 0

    render_stepper(has_video, any_zone_ok, has_run, has_events)

    if not runtime_status.valid:
        st.error(
            "Gói model runtime chưa hợp lệ nên chưa thể chạy suy luận video. "
            "Hãy kiểm tra thẻ Gói model runtime ở thanh bên trái để nạp đúng tệp ZIP hoặc bổ sung tệp thiếu.",
            icon=":material/error:",
        )

    # =========================================================================
    # CARD 1 · BƯỚC 1: NẠP VIDEO CCTV
    # =========================================================================
    with st.container(border=True):
        c1_head, c1_badge = st.columns([3.5, 1], vertical_alignment="center")
        with c1_head:
            st.markdown("#### :material/videocam: Bước 1 · Nạp video CCTV")
        with c1_badge:
            if has_video:
                st.badge(
                    f"Đã nạp: {st.session_state['demo_video_name']}",
                    icon=":material/check_circle:",
                    color="green",
                )
            else:
                st.badge("Chưa chọn video", icon=":material/pending:", color="orange")

        demo_videos = discover_demo_videos()
        col_mode, col_pick = st.columns([1.15, 1.85], vertical_alignment="bottom")
        with col_mode:
            source_mode = st.segmented_control(
                "Nguồn video đầu vào",
                options=["Clip trong thư mục demo", "Tải tệp MP4 lên"],
                default="Clip trong thư mục demo",
                selection_mode="single",
                key="demo_source_mode_seg",
            )
            if not source_mode:
                source_mode = "Clip trong thư mục demo"

        selected_video_path: Path | None = None
        with col_pick:
            if source_mode == "Clip trong thư mục demo":
                if demo_videos:
                    labels = [
                        str(p.relative_to(Path.cwd())) if p.is_relative_to(Path.cwd()) else p.name
                        for p in demo_videos
                    ]
                    chosen_idx = st.selectbox(
                        "Chọn clip MP4 trong `demo_videos/` hoặc thư mục dự án",
                        options=list(range(len(demo_videos))),
                        format_func=lambda i: labels[i],
                        key="demo_clip_selector",
                    )
                    selected_video_path = demo_videos[chosen_idx]
                else:
                    st.info(
                        "Chưa có tệp MP4 nào trong `demo_videos/`. Hãy chép clip vào `demo_videos/` hoặc chọn **Tải tệp MP4 lên**.",
                        icon=":material/folder_open:",
                    )
            else:
                uploaded = st.file_uploader(
                    "Tải tệp video MP4 từ máy tính (lưu cục bộ vào `local_data/uploads/`)",
                    type=["mp4", "mov", "mkv", "avi"],
                    key="demo_video_uploader",
                )
                if uploaded is not None:
                    selected_video_path = save_uploaded_video(uploaded.getvalue(), uploaded.name)

        if selected_video_path is not None:
            _switch_video(selected_video_path)

        active_video_path = (
            Path(st.session_state["demo_video_path"]) if st.session_state.get("demo_video_path") else None
        )
        if active_video_path is None:
            st.caption("Chọn hoặc tải lên một video MP4 để mở khóa Bước 2 (vẽ vùng cấm) và Bước 4 (chạy giám sát).")
            return

        vinfo = inspect_video(active_video_path)
        if not vinfo.ok:
            st.error(f"Lỗi giải mã video: {vinfo.error}", icon=":material/broken_image:")
            return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Độ phân giải", f"{vinfo.width} × {vinfo.height}", border=True, height="stretch")
        m2.metric("Thời lượng", f"{format_timestamp(vinfo.duration_s)} ({vinfo.duration_s:.1f}s)", border=True, height="stretch")
        m3.metric("Tốc độ khung hình (FPS)", f"{vinfo.fps:.2f}", border=True, height="stretch")
        m4.metric("Tổng khung hình", f"{vinfo.frame_count:,}", border=True, height="stretch")

    # Read preview frame
    preview_idx = min(int(st.session_state["demo_preview_frame_idx"]), max(0, vinfo.frame_count - 1))
    preview_bgr, prev_err = read_video_frame(active_video_path, preview_idx)
    if preview_bgr is None:
        st.error(f"Lỗi đọc khung hình xem trước: {prev_err}", icon=":material/broken_image:")
        return

    # =========================================================================
    # CARD 2 · BƯỚC 2 & BƯỚC 3: THIẾT LẬP VÙNG CẤM, OCR & ÂM THANH
    # =========================================================================
    with st.container(border=True):
        c2_head, c2_badge = st.columns([3.5, 1], vertical_alignment="center")
        with c2_head:
            st.markdown("#### :material/draw: Bước 2 & 3 · Vẽ vùng cấm, cấu hình OCR & Âm thanh")
        with c2_badge:
            n_valid_zones = len(collect_valid_zones(st.session_state["demo_zones"]))
            if n_valid_zones:
                st.badge(
                    f"{n_valid_zones} vùng hợp lệ / {len(st.session_state['demo_zones'])} vùng",
                    icon=":material/check_circle:",
                    color="green",
                )
            else:
                st.badge("Cần vẽ ít nhất 1 vùng ≥ 3 đỉnh", icon=":material/edit_location_alt:", color="orange")

        col_zone, col_cfg = st.columns([1.62, 1.0], gap="medium")

        with col_zone:
            with st.container(border=True):
                run_locked = st.session_state["demo_run_status"] in ("running", "paused")
                zones_state = st.session_state["demo_zones"]
                zm_sel, zm_add, zm_del = st.columns([2.6, 1.0, 1.2], vertical_alignment="bottom")
                with zm_sel:
                    st.selectbox(
                        "Vùng đang chỉnh sửa trên khung hình",
                        options=list(range(len(zones_state))),
                        format_func=lambda i: (
                            f"{i + 1}. {zones_state[i]['name']} · "
                            + (f"{len(zones_state[i]['polygon'])} đỉnh" if zones_state[i]["polygon"] else "chưa vẽ")
                        ),
                        key="demo_zone_select",
                        on_change=_cb_select_zone,
                        disabled=run_locked,
                        help="Chọn vùng cấm để vẽ/sửa. Các vùng còn lại hiển thị mờ màu xanh trên khung hình.",
                    )
                with zm_add:
                    st.button(
                        "Thêm vùng",
                        icon=":material/add_location_alt:",
                        on_click=_cb_add_zone,
                        disabled=run_locked or len(zones_state) >= MAX_ZONES,
                        width="stretch",
                        help=f"Tối đa {MAX_ZONES} vùng trên một clip.",
                    )
                with zm_del:
                    st.button(
                        "Xóa vùng này",
                        icon=":material/wrong_location:",
                        on_click=_cb_delete_zone,
                        disabled=run_locked,
                        width="stretch",
                        help="Xóa hẳn vùng đang chọn (nếu chỉ còn 1 vùng thì chỉ đặt lại).",
                    )
                st.caption(
                    "Mỗi vùng có tên và đa giác riêng. Xe dừng quá ngưỡng ở vùng nào sẽ được báo đúng tên vùng đó."
                )

            with st.container(border=True):
                z_top_l, z_top_r = st.columns([2.4, 1.2], vertical_alignment="center")
                with z_top_l:
                    st.markdown("**Khung hình vẽ đa giác vùng cấm (tọa độ chuẩn hóa [0, 1])**")
                with z_top_r:
                    with st.popover("Khung xem trước & tọa độ", icon=":material/tune:", width="stretch"):
                        if vinfo.frame_count > 1:
                            max_preview = max(0, vinfo.frame_count - 1)
                            new_pidx = st.slider(
                                "Chọn khung hình làm nền vẽ vùng",
                                min_value=0,
                                max_value=max_preview,
                                value=preview_idx,
                                step=max(1, int(round(vinfo.fps))),
                                key="demo_preview_slider",
                            )
                            if new_pidx != st.session_state["demo_preview_frame_idx"]:
                                st.session_state["demo_preview_frame_idx"] = new_pidx
                                st.rerun()
                        _sync_active_to_zones()
                        zones_with_points = [z for z in st.session_state["demo_zones"] if z["polygon"]]
                        if zones_with_points:
                            preview_overlay = draw_zones_preview(preview_bgr, zones_with_points)
                            st.image(
                                cv2.cvtColor(preview_overlay, cv2.COLOR_BGR2RGB),
                                caption="Xem lại tất cả vùng cấm: " + ", ".join(z["name"] for z in zones_with_points),
                                width="stretch",
                            )
                            coords_df = pd.DataFrame(
                                [
                                    {"Đỉnh": i + 1, "x [0,1]": round(p[0], 4), "y [0,1]": round(p[1], 4)}
                                    for i, p in enumerate(st.session_state["demo_polygon"])
                                ]
                            )
                            st.dataframe(coords_df, width="stretch", hide_index=True)
                        else:
                            st.caption("Chưa có đỉnh nào được vẽ trên khung hình.")

                img_data_url, orig_w, orig_h = encode_frame_jpeg_b64(preview_bgr)
                canvas_val = polygon_canvas(
                    image_data_url=img_data_url,
                    image_width=orig_w,
                    image_height=orig_h,
                    points=st.session_state["demo_polygon"],
                    zone_name=st.session_state["demo_zone_name"],
                    other_zones=[
                        {"name": z["name"], "points": z["polygon"]}
                        for i, z in enumerate(st.session_state["demo_zones"])
                        if i != st.session_state["demo_active_zone"] and z["polygon"]
                    ],
                    revision=st.session_state["demo_poly_revision"],
                    key=f"poly_canvas_{vinfo.name}_{preview_idx}",
                )

                if isinstance(canvas_val, dict):
                    val_rev = canvas_val.get("revision")
                    val_seq = canvas_val.get("seq", -1)
                    if val_rev == st.session_state["demo_poly_revision"] and val_seq != st.session_state["demo_poly_last_seq"]:
                        st.session_state["demo_poly_last_seq"] = val_seq
                        raw_pts = canvas_val.get("points", [])
                        st.session_state["demo_polygon"] = [(float(p[0]), float(p[1])) for p in raw_pts]

                poly_ok, poly_msg, clean_polygon = validate_polygon(st.session_state["demo_polygon"])

                with st.container(horizontal=True):
                    if st.button(
                        "Hoàn tác",
                        icon=":material/undo:",
                        disabled=len(st.session_state["demo_polygon"]) == 0,
                    ):
                        st.session_state["demo_polygon"] = st.session_state["demo_polygon"][:-1]
                        st.session_state["demo_poly_revision"] += 1
                        st.rerun()

                    if st.button(
                        "Xóa nét vẽ",
                        icon=":material/delete_outline:",
                        help="Xóa hết các đỉnh của vùng đang chọn (không xóa vùng khác).",
                        disabled=len(st.session_state["demo_polygon"]) == 0,
                    ):
                        st.session_state["demo_polygon"] = []
                        st.session_state["demo_poly_revision"] += 1
                        st.rerun()

                    if st.button(
                        "Khung mẫu",
                        icon=":material/crop_free:",
                        help="Đặt nhanh đa giác mẫu 4 đỉnh ở trung tâm khung hình",
                    ):
                        st.session_state["demo_polygon"] = list(DEFAULT_PRESET_POLYGON)
                        st.session_state["demo_poly_revision"] += 1
                        st.rerun()

                    if st.button(
                        "Lưu cấu hình clip",
                        icon=":material/save:",
                        disabled=not collect_valid_zones(st.session_state["demo_zones"]),
                        help="Lưu tất cả vùng hợp lệ của clip (vùng chưa vẽ sẽ bị bỏ qua).",
                    ):
                        try:
                            _sync_active_to_zones()
                            saved_cfg = save_clip_config(
                                vinfo.name,
                                zones=collect_valid_zones(st.session_state["demo_zones"]),
                                dwell_seconds=st.session_state["demo_dwell_seconds"],
                                plate_profile=st.session_state["demo_ocr_label"],
                            )
                            st.toast(f"Đã lưu cấu hình clip vào {saved_cfg.name}", icon=":material/check_circle:")
                        except Exception as exc:
                            st.error(f"Không thể lưu cấu hình: {exc}")

                    saved_for_clip = load_clip_config(vinfo.name)
                    if st.button(
                        "Nạp cấu hình",
                        icon=":material/folder_open:",
                        disabled=saved_for_clip is None,
                    ):
                        if saved_for_clip:
                            _apply_zones(saved_for_clip.get("zones"))
                            st.session_state["demo_dwell_seconds"] = float(saved_for_clip.get("dwell_seconds", 8.0))
                            st.session_state["demo_ocr_label"] = PROFILE_TO_OCR_LABEL.get(
                                saved_for_clip.get("plate_profile", "international"),
                                "Quốc tế",
                            )
                            st.session_state["demo_poly_revision"] += 1
                            st.toast("Đã nạp cấu hình đã lưu của clip.", icon=":material/folder_open:")
                            st.rerun()

                if poly_ok:
                    st.caption(f":green[:material/check_circle: {poly_msg}]")
                else:
                    st.caption(f":orange[:material/info: {poly_msg}]")

        with col_cfg:
            is_locked = st.session_state["demo_run_status"] in ("running", "paused")

            # Sub-card A: Zone + OCR configuration
            with st.container(border=True):
                st.markdown("**Cấu hình vùng & Bộ đọc biển số (OCR)**")
                zone_name = st.text_input(
                    "Tên vùng đang chỉnh sửa",
                    value=st.session_state["demo_zone_name"],
                    disabled=is_locked,
                    key=f"demo_zone_name_input_{st.session_state['demo_active_zone']}",
                    help="Hiển thị trên khung hình, nhật ký sự kiện và lời cảnh báo.",
                )
                st.session_state["demo_zone_name"] = zone_name.strip() or default_zone_name(
                    int(st.session_state["demo_active_zone"])
                )
                _sync_active_to_zones()

                dwell_seconds = st.number_input(
                    "Số giây dừng trước khi báo động (giây)",
                    min_value=1.0,
                    max_value=120.0,
                    value=float(st.session_state["demo_dwell_seconds"]),
                    step=0.5,
                    disabled=is_locked,
                    help="Mặc định 8 giây, tính theo timestamp của video.",
                )
                st.session_state["demo_dwell_seconds"] = float(dwell_seconds)

                ocr_label = st.segmented_control(
                    "Chế độ đọc biển số (OCR)",
                    options=["Quốc tế", "Việt Nam"],
                    default=st.session_state["demo_ocr_label"]
                    if st.session_state["demo_ocr_label"] in ("Quốc tế", "Việt Nam")
                    else "Quốc tế",
                    selection_mode="single",
                    disabled=is_locked,
                    help="Quốc tế → plate_profile='international' | Việt Nam → plate_profile='vietnam'.",
                )
                if ocr_label in ("Quốc tế", "Việt Nam"):
                    st.session_state["demo_ocr_label"] = ocr_label
                plate_profile = OCR_LABEL_TO_PROFILE[st.session_state["demo_ocr_label"]]

                prof_meta = runtime_status.ocr_profiles.get(plate_profile, {})
                if prof_meta:
                    st.caption(
                        f"Profile **`{plate_profile}`** → `{prof_meta.get('file', '?')}` (`{prof_meta.get('model', '?')}`)"
                    )

                with st.popover("Tùy chọn thiết bị & phát hiện xe", icon=":material/settings:", width="stretch"):
                    device_choice = st.selectbox(
                        "Thiết bị suy luận",
                        options=hw_info["device_options"],
                        format_func=lambda d: f"GPU CUDA ({hw_info['gpu_name']})"
                        if d != "cpu"
                        else "CPU (tương thích mọi máy)",
                        disabled=is_locked,
                        key="demo_device_choice",
                    )
                    vehicle_imgsz = st.select_slider(
                        "Kích thước ảnh đầu vào YOLO11s (`vehicle_imgsz`)",
                        options=[320, 480, 640, 800, 960],
                        value=320,
                        disabled=is_locked,
                        help=(
                            "320 khớp tỉ lệ camera trên cao (PKLot/StreetScene) và chạy nhanh trên CPU; "
                            "tăng lên 640–960 nếu xe ở rất xa và nhỏ."
                        ),
                        key="demo_vehicle_imgsz",
                    )
                    vehicle_conf = st.slider(
                        "Ngưỡng tin cậy phát hiện xe (`conf`)",
                        min_value=0.10,
                        max_value=0.50,
                        value=0.18,
                        step=0.02,
                        disabled=is_locked,
                        help="Mặc định 0.18 giúp giữ ByteTrack ổn định khi xe tối màu hoặc bị che một phần.",
                        key="demo_vehicle_conf",
                    )
                    check_point_mode = st.selectbox(
                        "Điểm kiểm tra vùng cấm",
                        options=list(CHECK_POINT_MODES.keys()),
                        format_func=lambda m: CHECK_POINT_MODES[m],
                        index=0,
                        disabled=is_locked,
                        help=(
                            "Tâm hộp xe (cx, cy) tránh báo nhầm các xe đỗ sát vỉa hè nghiêng chéo; "
                            "Cạnh dưới giữa (cx, y2) phù hợp góc camera thấp nhìn thẳng."
                        ),
                        key="demo_check_point_mode",
                    )
                    track_timeout = st.slider(
                        "Thời gian giữ bộ đếm khi mất dấu tạm (giây)",
                        min_value=0.5,
                        max_value=5.0,
                        value=2.5,
                        step=0.5,
                        disabled=is_locked,
                        help="Tránh reset bộ đếm về 0 khi xe bị người đi ngang hoặc che khuất ngắn.",
                        key="demo_track_timeout",
                    )
                    default_stride = 1 if (device_choice != "cpu" or vinfo.fps <= 20) else 2
                    frame_stride = st.slider(
                        "Bước khung hình (Frame stride)",
                        min_value=1,
                        max_value=5,
                        value=default_stride,
                        disabled=is_locked,
                        help="1 = xử lý mọi khung hình; 2–3 giúp phát mượt trên video FPS cao mà vẫn giữ timestamp video chuẩn.",
                        key="demo_frame_stride",
                    )

                if is_locked:
                    st.caption("Đang chạy hoặc tạm dừng — bấm **Dừng** hoặc **Chạy lại** để thay đổi cấu hình.")

            # Sub-card B: Browser Vietnamese speech test & rule summary
            with st.container(border=True):
                st.markdown("**Âm thanh cảnh báo (Tiếng Việt)**")
                render_audio_enable_control(mgr.run_id)
                st.caption(
                    "Ưu tiên lời cảnh báo có biển số nếu xác nhận cùng khung hình; "
                    "nếu chưa đọc được biển sẽ phát ngay cảnh báo chung và chỉ phát tối đa 1 lần mỗi sự kiện."
                )

    # =========================================================================
    # CARD 3 · BƯỚC 4: ĐIỀU KHIỂN & GIÁM SÁT TRỰC TIẾP
    # =========================================================================
    _sync_active_to_zones()
    valid_zones = collect_valid_zones(st.session_state["demo_zones"])
    zones_ok = bool(valid_zones)
    can_start = runtime_status.valid and zones_ok
    run_status = st.session_state["demo_run_status"]

    def _cb_start() -> None:
        if not (runtime_status.valid and zones_ok):
            return
        _reset_run_state(keep_polygon=True, queue_audio_reset=True)
        st.session_state["demo_run_status"] = "running"

    def _cb_pause() -> None:
        if st.session_state["demo_run_status"] == "running":
            st.session_state["demo_run_status"] = "paused"

    def _cb_resume() -> None:
        if st.session_state["demo_run_status"] == "paused":
            st.session_state["demo_run_status"] = "running"

    def _cb_stop() -> None:
        st.session_state["demo_run_status"] = "stopped"
        cur_mgr: RunEventManager | None = st.session_state.get("demo_event_manager")
        if cur_mgr is not None:
            st.session_state["demo_audio_nonce"] += 1
            st.session_state["demo_pending_audio_cmds"] = [
                {"action": "reset", "run_id": cur_mgr.run_id}
            ]

    def _cb_restart() -> None:
        if not (runtime_status.valid and zones_ok):
            return
        _reset_run_state(keep_polygon=True, queue_audio_reset=True)
        st.session_state["demo_run_status"] = "running"

    with st.container(border=True):
        r_head, r_dbg, r_legend = st.columns([1.8, 0.9, 1.5], vertical_alignment="center")
        with r_head:
            st.markdown("#### :material/smart_display: Bước 4 · Giám sát trực tiếp & Cảnh báo")
        with r_dbg:
            debug_mode = st.toggle(
                "Chế độ Debug",
                value=bool(st.session_state["demo_debug_mode"]),
                help="Vẽ điểm kiểm tra vùng thực tế, trạng thái trong/ngoài vùng, số giây đứng yên và lý do reset bộ đếm.",
                key="demo_debug_toggle",
            )
            st.session_state["demo_debug_mode"] = bool(debug_mode)
        with r_legend:
            st.html(
                """
                <div class="legend-bar" style="justify-content:flex-end;">
                  <span><span class="dot" style="background:#3482eb;"></span>Ngoài vùng</span>
                  <span><span class="dot" style="background:#f59e0b;"></span>Đang dừng</span>
                  <span><span class="dot" style="background:#ef4444;"></span>Vi phạm</span>
                </div>
                """
            )

        c_b1, c_b2, c_b3, c_b4, c_b5 = st.columns(5)
        c_b1.button(
            "Bắt đầu",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=(not can_start) or (run_status in ("running", "paused")),
            on_click=_cb_start,
        )
        c_b2.button(
            "Tạm dừng",
            icon=":material/pause:",
            width="stretch",
            disabled=(run_status != "running"),
            on_click=_cb_pause,
        )
        c_b3.button(
            "Tiếp tục",
            icon=":material/play_circle:",
            type="primary",
            width="stretch",
            disabled=(run_status != "paused"),
            on_click=_cb_resume,
        )
        c_b4.button(
            "Dừng",
            icon=":material/stop:",
            width="stretch",
            disabled=(run_status not in ("running", "paused")),
            on_click=_cb_stop,
        )
        c_b5.button(
            "Chạy lại",
            icon=":material/replay:",
            width="stretch",
            disabled=(not can_start),
            on_click=_cb_restart,
        )

        if st.session_state.get("demo_run_error"):
            st.error(st.session_state["demo_run_error"], icon=":material/error:")

        progress_slot = st.empty()
        status_line_slot = st.empty()

        col_live_video, col_live_side = st.columns([1.62, 1.0], gap="medium")
        with col_live_video:
            with st.container(border=True):
                st.markdown("**Khung hình xử lý theo thời gian video**")
                frame_slot = st.empty()
        with col_live_side:
            with st.container(border=True):
                st.markdown("**Cảnh báo đang hoạt động**")
                active_alert_slot = st.empty()
            with st.container(border=True):
                st.markdown("**Phương tiện đang theo dõi**")
                tracks_slot = st.empty()

        audio_dispatch_slot = st.empty()

        # Live execution loop
        if st.session_state["demo_run_status"] == "running" and can_start and runtime_status.runtime_dir is not None:
            mgr = st.session_state["demo_event_manager"]
            engine = st.session_state["demo_engine"]

            if engine is None:
                with st.spinner("Đang nạp mô hình YOLO11s ParkingAI + Detector biển số + OCR..."):
                    try:
                        engine = create_parkingai_engine(
                            runtime_status.runtime_dir,
                            zones=valid_zones,
                            dwell_seconds=float(st.session_state["demo_dwell_seconds"]),
                            plate_profile=plate_profile,
                            device=device_choice,
                            vehicle_imgsz=int(vehicle_imgsz),
                            vehicle_conf=float(vehicle_conf),
                            track_timeout=float(track_timeout),
                            check_point_mode=str(check_point_mode),
                        )
                        st.session_state["demo_engine"] = engine
                    except Exception as exc:
                        st.session_state["demo_run_status"] = "stopped"
                        st.session_state["demo_run_error"] = f"Không thể khởi tạo ParkingAI runtime: {exc}"
                        st.error(st.session_state["demo_run_error"])
                        st.stop()

            cap = cv2.VideoCapture(str(active_video_path))
            if not cap.isOpened():
                st.session_state["demo_run_status"] = "stopped"
                st.session_state["demo_run_error"] = f"Không thể mở video '{vinfo.name}' khi chạy."
                st.error(st.session_state["demo_run_error"])
            else:
                try:
                    start_frame = int(st.session_state["demo_next_frame_idx"])
                    if start_frame > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    cur_idx = start_frame
                    total_frames = max(1, vinfo.frame_count)
                    fps = vinfo.fps
                    stride = max(1, int(frame_stride))

                    while st.session_state["demo_run_status"] == "running":
                        ret, frame_bgr = cap.read()
                        if not ret or frame_bgr is None:
                            st.session_state["demo_run_status"] = "finished"
                            break

                        ts_s = cur_idx / fps
                        if ts_s <= st.session_state["demo_last_timestamp"]:
                            ts_s = st.session_state["demo_last_timestamp"] + (1.0 / max(fps, 1.0))

                        result = engine.process_frame(frame_bgr, ts_s)
                        annotated_bgr = annotate_runtime_frame(
                            frame_bgr,
                            polygon=valid_zones[0]["polygon"],
                            zone_name=valid_zones[0]["name"],
                            zones=valid_zones,
                            tracks=result["tracks"],
                            timestamp_s=ts_s,
                            dwell_threshold_s=float(st.session_state["demo_dwell_seconds"]),
                            plate_profile=plate_profile,
                            debug_mode=bool(st.session_state["demo_debug_mode"]),
                        )
                        audio_cmds = mgr.ingest_result(
                            result,
                            timestamp_s=ts_s,
                            annotated_frame_bgr=annotated_bgr,
                            raw_frame_bgr=frame_bgr,
                        )

                        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                        st.session_state["demo_last_timestamp"] = ts_s
                        st.session_state["demo_next_frame_idx"] = cur_idx + stride
                        st.session_state["demo_last_frame_rgb"] = annotated_rgb
                        st.session_state["demo_last_tracks"] = result["tracks"]
                        st.session_state["demo_frames_processed"] += 1

                        pct = min(1.0, (cur_idx + 1) / float(total_frames))
                        progress_slot.progress(pct)
                        status_line_slot.caption(
                            f"Đang chạy · Khung `{cur_idx + 1}/{total_frames}` ({pct * 100:.1f}%) · "
                            f"Thời điểm video: `{format_timestamp(ts_s)} / {format_timestamp(vinfo.duration_s)}` · "
                            f"Đang theo dõi: `{len(result['tracks'])}` xe · Sự kiện vi phạm: `{len(mgr.events)}`"
                        )
                        frame_slot.image(annotated_rgb, width="stretch")
                        _render_active_alerts_block(
                            active_alert_slot,
                            mgr.get_active_events(),
                            interactive_replay=False,
                        )
                        _render_tracks_summary(
                            tracks_slot,
                            result["tracks"],
                            float(st.session_state["demo_dwell_seconds"]),
                            debug_mode=bool(st.session_state["demo_debug_mode"]),
                        )

                        if audio_cmds:
                            st.session_state["demo_audio_nonce"] += 1
                            with audio_dispatch_slot:
                                dispatch_audio_commands(audio_cmds, nonce=st.session_state["demo_audio_nonce"])

                        skipped_eof = False
                        for _ in range(stride - 1):
                            if not cap.grab():
                                skipped_eof = True
                                break
                        cur_idx += stride
                        if skipped_eof:
                            st.session_state["demo_run_status"] = "finished"
                            break
                except Exception as exc:
                    st.session_state["demo_run_status"] = "stopped"
                    st.session_state["demo_run_error"] = f"Lỗi trong quá trình xử lý video: {exc}"
                finally:
                    cap.release()

                if st.session_state["demo_run_status"] == "finished":
                    mgr.persist_logs()
                    st.rerun()
        else:
            total_frames = max(1, vinfo.frame_count)
            cur_idx = min(int(st.session_state["demo_next_frame_idx"]), total_frames)
            pct = min(1.0, cur_idx / float(total_frames)) if st.session_state["demo_frames_processed"] > 0 else 0.0
            progress_slot.progress(1.0 if run_status == "finished" else pct)

            status_text_map = {
                "idle": "Sẵn sàng chạy. Hãy kiểm tra vùng cấm, bấm Bật và thử âm thanh rồi chọn Bắt đầu.",
                "paused": f"Đang tạm dừng tại khung {cur_idx}/{total_frames} ({format_timestamp(max(0.0, st.session_state['demo_last_timestamp']))}). Chọn Tiếp tục để giữ nguyên tracker.",
                "stopped": f"Đã dừng tại khung {cur_idx}/{total_frames} ({format_timestamp(max(0.0, st.session_state['demo_last_timestamp']))}). Nhật ký sự kiện được giữ nguyên bên dưới.",
                "finished": f"Đã xử lý hoàn tất video {vinfo.name} ({format_timestamp(vinfo.duration_s)}). Tổng cộng {len(mgr.events)} sự kiện vi phạm.",
            }
            if run_status == "finished":
                status_line_slot.success(status_text_map[run_status], icon=":material/check_circle:")
            else:
                status_line_slot.caption(status_text_map.get(run_status, ""))

            if st.session_state["demo_last_frame_rgb"] is not None:
                frame_slot.image(st.session_state["demo_last_frame_rgb"], width="stretch")
            else:
                initial_preview = draw_zones_preview(
                    preview_bgr,
                    [z for z in st.session_state["demo_zones"] if z["polygon"]],
                )
                frame_slot.image(
                    cv2.cvtColor(initial_preview, cv2.COLOR_BGR2RGB),
                    caption="Khung hình xem trước trước khi chạy",
                    width="stretch",
                )

            _render_active_alerts_block(
                active_alert_slot,
                mgr.get_active_events(),
                interactive_replay=True,
            )
            _render_tracks_summary(
                tracks_slot,
                st.session_state["demo_last_tracks"],
                float(st.session_state["demo_dwell_seconds"]),
                debug_mode=bool(st.session_state["demo_debug_mode"]),
            )

    # =========================================================================
    # CARD 4 · BƯỚC 5: NHẬT KÝ SỰ KIỆN & BẰNG CHỨNG
    # =========================================================================
    _render_event_log_card(mgr)
