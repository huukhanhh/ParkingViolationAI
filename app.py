"""ParkingAI · Ứng dụng Streamlit demo bảo vệ đồ án giám sát đỗ xe trái phép & ALPR."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.runtime_manager import (
    RuntimeValidationResult,
    detect_hardware,
    discover_runtime_sources,
    save_uploaded_runtime_zip,
    validate_runtime_dir,
    validate_runtime_source,
)
from ui.demo_page import render_demo_page
from ui.evaluation_page import render_evaluation_page
from ui.styles import inject_styles


def _resolve_runtime_in_sidebar() -> RuntimeValidationResult:
    with st.sidebar.container(border=True):
        st.markdown("#### :material/inventory_2: Gói model runtime")

        uploaded_zip = st.file_uploader(
            "Tải lên `ParkingAI_ALPR_Runtime.zip`",
            type=["zip"],
            help="Tự động giải nén cục bộ vào `local_data/runtime_extracted/` và xác minh manifest.",
            key="sidebar_runtime_zip_uploader",
        )

        if uploaded_zip is not None:
            sig = f"{uploaded_zip.name}:{len(uploaded_zip.getvalue())}"
            if st.session_state.get("_uploaded_zip_sig") != sig:
                try:
                    extracted_dir = save_uploaded_runtime_zip(uploaded_zip.getvalue(), uploaded_zip.name)
                    st.session_state["_uploaded_zip_sig"] = sig
                    st.session_state["_uploaded_runtime_dir"] = str(extracted_dir)
                    st.session_state["_uploaded_runtime_label"] = f"ZIP tải lên: {uploaded_zip.name}"
                except Exception as exc:
                    st.error(f"Lỗi giải nén tệp ZIP tải lên: {exc}")

        sources = discover_runtime_sources()
        if st.session_state.get("_uploaded_runtime_dir"):
            sources.insert(
                0,
                {
                    "kind": "uploaded",
                    "path": Path(st.session_state["_uploaded_runtime_dir"]),
                    "label": st.session_state.get("_uploaded_runtime_label", "ZIP đã tải lên"),
                },
            )

        if not sources:
            st.error(
                "Chưa tìm thấy `ParkingAI_ALPR_Runtime.zip` hoặc thư mục `ParkingAI_ALPR_Runtime/` trong workspace."
            )
            return RuntimeValidationResult(
                valid=False,
                errors=[
                    "Chưa tìm thấy gói model. Hãy đặt `ParkingAI_ALPR_Runtime.zip` vào thư mục gốc dự án hoặc tải lên ở thanh bên."
                ],
            )

        labels = [s["label"] for s in sources]
        selected_idx = st.selectbox(
            "Nguồn gói model đang dùng",
            options=list(range(len(sources))),
            format_func=lambda i: labels[i],
            key="sidebar_runtime_selector",
        )
        chosen = sources[selected_idx]
        verify_sha = st.checkbox("Kiểm tra SHA-256 trọng số", value=False, key="sidebar_verify_sha")

        if chosen["kind"] == "uploaded":
            status = validate_runtime_dir(chosen["path"], source_label=chosen["label"], verify_sha256=verify_sha)
        else:
            status = validate_runtime_source(chosen["path"], verify_sha256=verify_sha)

        if status.valid:
            if status.is_smoke:
                st.warning(
                    f"Gói kiểm thử quy trình (`profile={status.profile}`), không phải trọng số huấn luyện đầy đủ.",
                    icon=":material/science:",
                )
            else:
                st.success(
                    f"Gói hợp lệ (`profile={status.profile}`, `schema={status.schema_version}`)",
                    icon=":material/verified:",
                )
        else:
            for err in status.errors:
                st.error(err, icon=":material/error:")

        if status.missing_files:
            st.warning(
                "Tệp cần bổ sung: " + ", ".join(f"`{f}`" for f in status.missing_files),
                icon=":material/warning:",
            )

        for warn in status.warnings:
            if not (status.is_smoke and "kiểm thử quy trình" in warn):
                st.warning(warn, icon=":material/warning:")

        if status.manifest:
            with st.expander("Chi tiết manifest", icon=":material/description:", expanded=False):
                assets = status.manifest.get("assets", {})
                st.markdown(f"- **Xe (demo):** `{assets.get('vehicle', '—')}` *(YOLO11s fine-tuned)*")
                st.markdown(
                    f"- **Khoanh biển:** `{assets.get('plate', '—')}` *(imgsz={status.manifest.get('plate_imgsz', '—')})*"
                )
                for prof in ("international", "vietnam"):
                    cfg = status.ocr_profiles.get(prof)
                    if cfg:
                        st.markdown(f"- **OCR `{prof}`:** `{cfg.get('file')}` (`{cfg.get('model')}`)")
                    else:
                        st.markdown(f"- **OCR `{prof}`:** Thiếu")
                th = status.manifest.get("thresholds", {})
                st.markdown(
                    f"- **Ngưỡng OCR:** `{th.get('ocr', '—')}` · **Khung đồng thuận:** `{th.get('min_consistent_frames', '—')}`"
                )
                if status.sha256_checks:
                    for fname, ok in status.sha256_checks.items():
                        st.markdown(f"- SHA-256 `{fname}`: {'Khớp' if ok else 'Không khớp'}")

    return status


def _render_hero_header(runtime_status: RuntimeValidationResult, hw_info: dict) -> None:
    if runtime_status.valid and not runtime_status.is_smoke:
        model_pill = f'<span class="hero-pill ok">● Runtime: {runtime_status.profile} (schema {runtime_status.schema_version})</span>'
    elif runtime_status.valid and runtime_status.is_smoke:
        model_pill = f'<span class="hero-pill warn">● Runtime: {runtime_status.profile} (kiểm thử quy trình)</span>'
    else:
        model_pill = '<span class="hero-pill err">● Runtime: Chưa hợp lệ</span>'

    hw_pill = (
        f'<span class="hero-pill ok">● GPU: {hw_info["gpu_name"]}</span>'
        if hw_info["cuda_available"]
        else '<span class="hero-pill">● Chế độ chạy: CPU cục bộ</span>'
    )

    st.html(
        f"""
        <div class="hero-header">
          <div>
            <h1>ParkingAI · Giám sát đỗ xe trái phép &amp; Nhận diện biển số (ALPR)</h1>
            <p>YOLO11s fine-tuned · ByteTrack · OCR Quốc tế &amp; Việt Nam · Cảnh báo giọng nói tiếng Việt chạy cục bộ</p>
          </div>
          <div class="hero-pills">
            {model_pill}
            {hw_pill}
          </div>
        </div>
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="ParkingAI · Giám sát đỗ xe trái phép & ALPR",
        page_icon=":material/local_parking:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    hw_info = detect_hardware()

    with st.sidebar:
        with st.container(border=True):
            st.markdown("#### :material/explore: Điều hướng")
            page = st.radio(
                "Chọn trang làm việc",
                options=["🎥 Demo Video & Cảnh báo", "📊 Đánh giá Mô hình"],
                label_visibility="collapsed",
                key="main_nav_page",
            )

    runtime_status = _resolve_runtime_in_sidebar()

    with st.sidebar.container(border=True):
        st.markdown("#### :material/memory: Thiết bị xử lý")
        if hw_info["cuda_available"]:
            st.badge(f"GPU: {hw_info['gpu_name']}", icon=":material/bolt:", color="green")
        else:
            st.badge("CPU cục bộ (không có GPU CUDA)", icon=":material/computer:", color="blue")
        st.caption("Toàn bộ video, cấu hình vùng và bằng chứng sự kiện được lưu cục bộ trên máy.")

    _render_hero_header(runtime_status, hw_info)

    if page == "🎥 Demo Video & Cảnh báo":
        render_demo_page(runtime_status, hw_info)
    else:
        render_evaluation_page(runtime_status)


if __name__ == "__main__":
    main()
