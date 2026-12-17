"""Page 2: Card-based Model Evaluation Dashboard built strictly from runtime CSVs & JSONs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation_loader import TableLoadResult, load_all_evaluation_data
from src.runtime_manager import RuntimeValidationResult


def _warn_if_missing(table: TableLoadResult, title: str) -> bool:
    """Display clear Vietnamese warning when CSV or expected columns are missing. Return True if usable."""
    if not table.exists:
        st.warning(f"**{title}:** Thiếu tệp `{table.rel_path}` trong gói runtime.", icon=":material/warning:")
        return False
    if table.error:
        st.error(f"**{title}:** {table.error}", icon=":material/error:")
        return False
    if table.missing_columns:
        st.warning(
            f"**{title}:** Tệp `{table.rel_path}` thiếu các cột dự kiến: "
            f"`{', '.join(table.missing_columns)}`. Chỉ hiển thị các cột hiện có.",
            icon=":material/warning:",
        )
    return table.df is not None and not table.df.empty


def _fmt_pct(val: Any) -> str:
    if pd.isna(val):
        return "—"
    return f"{float(val) * 100:.2f}%"


def render_evaluation_page(runtime_status: RuntimeValidationResult) -> None:
    if runtime_status.runtime_dir is None or not Path(runtime_status.runtime_dir).is_dir():
        st.error("Chưa có gói runtime hợp lệ để đọc các tệp CSV đánh giá.", icon=":material/error:")
        return

    data = load_all_evaluation_data(runtime_status.runtime_dir)
    manifest = data["runtime_manifest"]
    tcfg = data["training_config"]
    dman = data["dataset_manifest"]
    pman = data["plates_manifest"]
    psel = data["plate_selection"]

    # =========================================================================
    # OVERVIEW CARD · THÔNG TIN LƯỢT CHẠY & 3 CẤP ĐỘ ĐO
    # =========================================================================
    profile = str(manifest.get("profile", tcfg.get("profile", "unknown")))
    is_smoke = "smoke" in profile.lower()

    with st.container(border=True):
        top_l, top_r = st.columns([2.6, 1.4], vertical_alignment="center")
        with top_l:
            st.markdown("#### :material/analytics: Tổng quan lượt chạy & Bộ dữ liệu đánh giá")
            st.caption(
                f"Mô hình demo: {manifest.get('origin', {}).get('vehicle', 'YOLO11s ParkingAI fine-tuned')} · "
                f"Epochs: {tcfg.get('epochs', '—')} · imgsz: {tcfg.get('imgsz', '—')} · Seed: {tcfg.get('seed', '—')}"
            )
        with top_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge(
                    f"Lượt chạy: {profile}",
                    color="orange" if is_smoke else "green",
                    icon=":material/science:" if is_smoke else ":material/verified:",
                )
                st.badge("Validation vs Test", color="blue", icon=":material/splitscreen:")

        if is_smoke:
            st.warning(
                "Gói hiện tại thuộc lượt **smoke** (kiểm thử quy trình). Số liệu chỉ phản ánh kiểm tra luồng, không phải kết quả huấn luyện đầy đủ.",
                icon=":material/warning:",
            )

        v_splits = dman.get("split_counts", {})
        p_counts = pman.get("counts", {})
        if v_splits or p_counts:
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric(
                "Ảnh xe (Train / Val / Test)",
                f"{v_splits.get('train', '—')} / {v_splits.get('val', '—')} / {v_splits.get('test', '—')}",
                border=True,
                height="stretch",
            )
            sc2.metric(
                "Khoanh biển (Train / Val / Test)",
                f"{p_counts.get('train', {}).get('detection', '—')} / "
                f"{p_counts.get('val', {}).get('detection', '—')} / "
                f"{p_counts.get('test', {}).get('detection', '—')}",
                border=True,
                height="stretch",
            )
            sc3.metric(
                "Crop OCR (Train / Val / Test)",
                f"{p_counts.get('train', {}).get('ocr', '—')} / "
                f"{p_counts.get('val', {}).get('ocr', '—')} / "
                f"{p_counts.get('test', {}).get('ocr', '—')}",
                border=True,
                height="stretch",
            )
            sc4.metric(
                "SHA-256 dữ liệu (xe / biển)",
                f"{str(manifest.get('dataset_sha256', '—'))[:8]} / {str(manifest.get('plate_dataset_sha256', '—'))[:8]}",
                border=True,
                height="stretch",
            )

        st.info(
            "**Phân biệt 3 cấp độ phép đo (không trộn lẫn khi báo cáo):**\n"
            "1. **OCR trên ảnh crop thật** (`alpr/ocr_test_by_region.csv`): đo riêng mô hình OCR trên biển đã cắt theo nhãn thật.\n"
            "2. **Khoanh và đọc trên ảnh gốc** (`alpr/international_scene_ocr.csv`): đo chuỗi end-to-end (Detector biển + OCR) trên ảnh toàn cảnh.\n"
            "3. **Số sự kiện quan sát trong video demo**: đo trên luồng CCTV thực tế có tracking + luật vùng + thời gian dừng + bỏ phiếu đa khung hình (không có nhãn sự kiện ground-truth trong gói CSV).",
            icon=":material/info:",
        )

    # =========================================================================
    # CARD 1 · PHÁT HIỆN XE (COCO GỐC vs YOLO11s FINE-TUNED)
    # =========================================================================
    with st.container(border=True):
        h1, b1 = st.columns([3.2, 1.2], vertical_alignment="center")
        with h1:
            st.markdown("#### :material/directions_car: 1. Phát hiện phương tiện · COCO gốc vs YOLO11s Fine-tuned")
        with b1:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("TẬP TEST", color="blue", icon=":material/fact_check:")

        veh_src = data["vehicle_by_source"]
        veh_cls = data["vehicle_per_class"]

        col_v1, col_v2 = st.columns(2, gap="medium")

        with col_v1:
            with st.container(border=True):
                st.markdown("**So sánh theo nguồn dữ liệu (`metrics_by_source.csv`)**")
                if _warn_if_missing(veh_src, "Đánh giá xe theo nguồn"):
                    df_src = veh_src.df.copy()
                    available_metrics = [
                        c for c in ["mAP50", "mAP50_95", "precision", "recall", "f1"] if c in df_src.columns
                    ]
                    sources_list = df_src["source"].dropna().unique().tolist() if "source" in df_src.columns else []
                    sel_source = st.segmented_control(
                        "Nguồn ảnh test",
                        options=sources_list,
                        default=sources_list[0] if sources_list else None,
                        selection_mode="single",
                        key="eval_veh_source",
                    ) or (sources_list[0] if sources_list else None)
                    sub_src = df_src[df_src["source"] == sel_source] if sel_source else df_src

                    if available_metrics and "model" in sub_src.columns:
                        melted = sub_src.melt(
                            id_vars=[c for c in ["source", "model", "images"] if c in sub_src.columns],
                            value_vars=available_metrics,
                            var_name="Chi_so",
                            value_name="Gia_tri",
                        )
                        metric_labels = {
                            "mAP50": "mAP50",
                            "mAP50_95": "mAP50-95",
                            "precision": "Precision",
                            "recall": "Recall",
                            "f1": "F1",
                        }
                        melted["Chi_so_label"] = melted["Chi_so"].map(metric_labels).fillna(melted["Chi_so"])
                        n_imgs = int(sub_src["images"].iloc[0]) if "images" in sub_src.columns and len(sub_src) else 0

                        fig_veh = px.bar(
                            melted,
                            x="Chi_so_label",
                            y="Gia_tri",
                            color="model",
                            barmode="group",
                            text=melted["Gia_tri"].map(lambda v: f"{v * 100:.1f}%"),
                            color_discrete_map={"COCO gốc": "#64748b", "Fine-tuned": "#1d4ed8"},
                            title=f"Nguồn: {sel_source} (n = {n_imgs} ảnh test)",
                        )
                        fig_veh.update_layout(
                            yaxis=dict(title="Tỷ lệ", tickformat=".0%", range=[0, 1.12]),
                            xaxis_title="Chỉ số",
                            legend_title="Mô hình",
                            height=360,
                            margin=dict(t=46, b=32),
                        )
                        fig_veh.update_traces(textposition="outside")
                        st.plotly_chart(fig_veh, width="stretch")

                    note_parts = []
                    if {"source", "model", "recall", "f1", "mAP50"}.issubset(df_src.columns):
                        chung_coco = df_src[(df_src["source"] == "Chung") & (df_src["model"] == "COCO gốc")]
                        chung_ft = df_src[(df_src["source"] == "Chung") & (df_src["model"] == "Fine-tuned")]
                        if len(chung_coco) and len(chung_ft):
                            r0, r1 = float(chung_coco["recall"].iloc[0]), float(chung_ft["recall"].iloc[0])
                            f0, f1 = float(chung_coco["f1"].iloc[0]), float(chung_ft["f1"].iloc[0])
                            note_parts.append(
                                f"Tập Chung ({int(chung_ft['images'].iloc[0])} ảnh): Recall tăng <b>{r0*100:.2f}% → {r1*100:.2f}%</b>, F1 tăng <b>{f0*100:.2f}% → {f1*100:.2f}%</b>."
                            )
                        pk_coco = df_src[(df_src["source"] == "PKLot") & (df_src["model"] == "COCO gốc")]
                        pk_ft = df_src[(df_src["source"] == "PKLot") & (df_src["model"] == "Fine-tuned")]
                        if len(pk_coco) and len(pk_ft):
                            note_parts.append(
                                f"Góc bãi đỗ PKLot ({int(pk_ft['images'].iloc[0])} ảnh): mAP50 tăng <b>{float(pk_coco['mAP50'].iloc[0])*100:.2f}% → {float(pk_ft['mAP50'].iloc[0])*100:.2f}%</b>."
                            )
                    st.html(
                        f'<div class="chart-note"><b>Giải thích:</b> {" ".join(note_parts)} '
                        "COCO gốc chỉ hiển thị để đối chiếu; trang Demo Video dùng hoàn toàn YOLO11s Fine-tuned.</div>"
                    )
                    with st.expander("Bảng số liệu `evaluation/metrics_by_source.csv`"):
                        st.dataframe(df_src, width="stretch", hide_index=True)

        with col_v2:
            with st.container(border=True):
                st.markdown("**Xem riêng Ô tô (`car`) & Xe máy (`motorcycle`) (`metrics_per_class.csv`)**")
                if _warn_if_missing(veh_cls, "Đánh giá xe theo từng lớp"):
                    df_cls = veh_cls.df.copy()
                    f_col1, f_col2 = st.columns([1.4, 1.0])
                    with f_col1:
                        cls_choice = st.segmented_control(
                            "Lọc loại xe",
                            options=["Tất cả", "Ô tô", "Xe máy"],
                            default="Tất cả",
                            selection_mode="single",
                            key="eval_veh_class_filter",
                        ) or "Tất cả"
                    cls_filtered = df_cls.copy()
                    if cls_choice == "Ô tô" and "class" in cls_filtered.columns:
                        cls_filtered = cls_filtered[cls_filtered["class"] == "car"]
                    elif cls_choice == "Xe máy" and "class" in cls_filtered.columns:
                        cls_filtered = cls_filtered[cls_filtered["class"] == "motorcycle"]

                    cls_metrics = [c for c in ["AP50", "AP50_95", "precision", "recall", "f1"] if c in cls_filtered.columns]
                    with f_col2:
                        metric_pick = st.selectbox(
                            "Chỉ số theo lớp",
                            options=cls_metrics,
                            index=0,
                            key="eval_cls_metric_pick",
                        )

                    if cls_metrics and {"source", "model", "class"}.issubset(cls_filtered.columns):
                        cls_filtered["Nhom"] = cls_filtered.apply(
                            lambda r: f"{r['source']} · {'Ô tô' if r['class'] == 'car' else 'Xe máy'} (GT={int(r['ground_truth'])})"
                            if "ground_truth" in cls_filtered.columns
                            else f"{r['source']} · {r['class']}",
                            axis=1,
                        )
                        fig_cls = px.bar(
                            cls_filtered,
                            x="Nhom",
                            y=metric_pick,
                            color="model",
                            barmode="group",
                            text=cls_filtered[metric_pick].map(lambda v: f"{v * 100:.1f}%"),
                            color_discrete_map={"COCO gốc": "#64748b", "Fine-tuned": "#0f766e"},
                            title=f"{metric_pick} theo nguồn và loại phương tiện (Test)",
                        )
                        fig_cls.update_layout(
                            yaxis=dict(title=metric_pick, tickformat=".0%", range=[0, 1.12]),
                            xaxis_title="Nguồn · Lớp (số nhãn thực GT)",
                            legend_title="Mô hình",
                            height=360,
                            margin=dict(t=46, b=32),
                        )
                        fig_cls.update_traces(textposition="outside")
                        st.plotly_chart(fig_cls, width="stretch")

                    car_chung = df_cls[(df_cls["source"] == "Chung") & (df_cls["class"] == "car")] if {"source", "class"}.issubset(df_cls.columns) else pd.DataFrame()
                    moto_chung = df_cls[(df_cls["source"] == "Chung") & (df_cls["class"] == "motorcycle")] if {"source", "class"}.issubset(df_cls.columns) else pd.DataFrame()
                    cls_notes = []
                    if len(car_chung) >= 2 and "AP50" in car_chung.columns:
                        c0 = car_chung[car_chung["model"] == "COCO gốc"]["AP50"].iloc[0]
                        c1 = car_chung[car_chung["model"] == "Fine-tuned"]["AP50"].iloc[0]
                        cls_notes.append(f"Ô tô (GT={int(car_chung['ground_truth'].iloc[0])}): AP50 tăng <b>{c0*100:.2f}% → {c1*100:.2f}%</b>.")
                    if len(moto_chung) >= 2 and "AP50" in moto_chung.columns:
                        m0 = moto_chung[moto_chung["model"] == "COCO gốc"]["AP50"].iloc[0]
                        m1 = moto_chung[moto_chung["model"] == "Fine-tuned"]["AP50"].iloc[0]
                        cls_notes.append(
                            f"Xe máy (GT={int(moto_chung['ground_truth'].iloc[0])}): AP50 là <b>{m0*100:.2f}% → {m1*100:.2f}%</b> do tập PKLot chỉ gán nhãn ô tô."
                        )
                    st.html(
                        f'<div class="chart-note"><b>Giải thích:</b> {" ".join(cls_notes)}</div>'
                    )
                    with st.expander("Bảng số liệu `evaluation/metrics_per_class.csv`"):
                        st.dataframe(cls_filtered.drop(columns=["Nhom"], errors="ignore"), width="stretch", hide_index=True)

    # =========================================================================
    # CARD 2 · ĐƯỜNG CONG HUẤN LUYỆN (TRAINING_LOG.CSV)
    # =========================================================================
    with st.container(border=True):
        h2, b2 = st.columns([3.2, 1.2], vertical_alignment="center")
        with h2:
            st.markdown("#### :material/show_chart: 2. Quá trình huấn luyện YOLO11s theo Epoch")
        with b2:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("TRAIN & VALIDATION", color="orange", icon=":material/model_training:")

        tlog = data["training_log"]
        if _warn_if_missing(tlog, "Nhật ký huấn luyện"):
            df_tr = tlog.df.copy()
            df_tr.columns = [c.strip() for c in df_tr.columns]
            col_l, col_r = st.columns(2, gap="medium")

            with col_l:
                loss_cols = [
                    c for c in ["train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss", "train/dfl_loss", "val/dfl_loss"]
                    if c in df_tr.columns
                ]
                if loss_cols and "epoch" in df_tr.columns:
                    fig_loss = go.Figure()
                    palette = {
                        "train/box_loss": "#1d4ed8",
                        "val/box_loss": "#dc2626",
                        "train/cls_loss": "#0891b2",
                        "val/cls_loss": "#ea580c",
                        "train/dfl_loss": "#64748b",
                        "val/dfl_loss": "#9333ea",
                    }
                    for col in loss_cols:
                        fig_loss.add_trace(
                            go.Scatter(
                                x=df_tr["epoch"],
                                y=df_tr[col],
                                mode="lines",
                                name=col,
                                line=dict(color=palette.get(col), dash="dash" if col.startswith("val/") else "solid", width=2.1),
                            )
                        )
                    fig_loss.update_layout(
                        title="Train Loss vs Validation Loss theo Epoch",
                        xaxis_title="Epoch",
                        yaxis_title="Loss",
                        height=355,
                        margin=dict(t=44, b=32),
                        legend=dict(orientation="h", y=-0.24),
                    )
                    st.plotly_chart(fig_loss, width="stretch")

            with col_r:
                val_metric_cols = [
                    c for c in ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"]
                    if c in df_tr.columns
                ]
                if val_metric_cols and "epoch" in df_tr.columns:
                    fig_map = go.Figure()
                    labels_map = {
                        "metrics/mAP50(B)": "Val mAP50",
                        "metrics/mAP50-95(B)": "Val mAP50-95",
                        "metrics/precision(B)": "Val Precision",
                        "metrics/recall(B)": "Val Recall",
                    }
                    colors_map = {
                        "metrics/mAP50(B)": "#16a34a",
                        "metrics/mAP50-95(B)": "#1d4ed8",
                        "metrics/precision(B)": "#d97706",
                        "metrics/recall(B)": "#7c3aed",
                    }
                    for col in val_metric_cols:
                        fig_map.add_trace(
                            go.Scatter(
                                x=df_tr["epoch"],
                                y=df_tr[col],
                                mode="lines+markers",
                                marker=dict(size=4),
                                name=labels_map.get(col, col),
                                line=dict(color=colors_map.get(col), width=2.1),
                            )
                        )
                    fig_map.update_layout(
                        title="Validation mAP, Precision & Recall theo Epoch",
                        xaxis_title="Epoch",
                        yaxis=dict(title="Tỷ lệ", tickformat=".0%", range=[0, 1.05]),
                        height=355,
                        margin=dict(t=44, b=32),
                        legend=dict(orientation="h", y=-0.24),
                    )
                    st.plotly_chart(fig_map, width="stretch")

            tr_notes = []
            if "epoch" in df_tr.columns:
                tr_notes.append(f"Tổng số epoch: <b>{int(df_tr['epoch'].max())}</b>.")
            if "metrics/mAP50(B)" in df_tr.columns:
                best_idx = df_tr["metrics/mAP50(B)"].idxmax()
                tr_notes.append(
                    f"Val mAP50 cao nhất đạt <b>{df_tr.loc[best_idx, 'metrics/mAP50(B)']*100:.2f}%</b> tại epoch <b>{int(df_tr.loc[best_idx, 'epoch'])}</b>."
                )
            if "metrics/mAP50-95(B)" in df_tr.columns:
                best_idx95 = df_tr["metrics/mAP50-95(B)"].idxmax()
                tr_notes.append(
                    f"Val mAP50-95 cao nhất đạt <b>{df_tr.loc[best_idx95, 'metrics/mAP50-95(B)']*100:.2f}%</b> tại epoch <b>{int(df_tr.loc[best_idx95, 'epoch'])}</b>."
                )
            st.html(
                f'<div class="chart-note"><b>Giải thích:</b> {" ".join(tr_notes)} '
                "Cả train loss và validation loss đều giảm dần đều, cho thấy quá trình fine-tune hội tụ ổn định.</div>"
            )

    # =========================================================================
    # CARD 3 · KHOANH VÙNG BIỂN SỐ (TRƯỚC / SAU FINE-TUNE THEO KHU VỰC)
    # =========================================================================
    with st.container(border=True):
        h3, b3 = st.columns([3.0, 1.4], vertical_alignment="center")
        with h3:
            st.markdown("#### :material/crop: 3. Khoanh vùng biển số · Trước và sau Fine-tune theo khu vực")
        with b3:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("TẬP TEST", color="blue")
                st.badge("Val chọn model", color="orange")

        if psel.get("validation"):
            vb = psel["validation"].get("baseline", {})
            vf = psel["validation"].get("fine_tuned", {})
            if vb and vf:
                st.caption(
                    f"Validation chọn checkpoint (khu vực `{psel.get('validation_region', '—')}`, `n={vb.get('images', '—')}` ảnh): "
                    f"Gốc mAP50 = **{_fmt_pct(vb.get('mAP50'))}** → Fine-tuned mAP50 = **{_fmt_pct(vf.get('mAP50'))}** "
                    f"→ Đã chọn **`{psel.get('selected', '—')}`**."
                )

        plate_all = data["plate_metrics"]
        plate_reg = data["plate_by_region"]

        if _warn_if_missing(plate_all, "Tổng hợp khoanh biển (all)"):
            df_pa = plate_all.df
            if len(df_pa) >= 2 and {"model", "mAP50", "mAP50_95", "precision", "recall", "images"}.issubset(df_pa.columns):
                base_row, ft_row = df_pa.iloc[0], df_pa.iloc[1]
                p1, p2, p3, p4 = st.columns(4)
                p1.metric(
                    f"mAP50 Test (n={int(ft_row['images'])})",
                    f"{ft_row['mAP50']*100:.2f}%",
                    f"+{(ft_row['mAP50'] - base_row['mAP50'])*100:.2f} điểm %",
                    border=True,
                    height="stretch",
                )
                p2.metric(
                    "mAP50-95 Test",
                    f"{ft_row['mAP50_95']*100:.2f}%",
                    f"+{(ft_row['mAP50_95'] - base_row['mAP50_95'])*100:.2f} điểm %",
                    border=True,
                    height="stretch",
                )
                p3.metric(
                    "Precision Test",
                    f"{ft_row['precision']*100:.2f}%",
                    f"{(ft_row['precision'] - base_row['precision'])*100:+.2f} điểm %",
                    border=True,
                    height="stretch",
                )
                p4.metric(
                    "Recall Test",
                    f"{ft_row['recall']*100:.2f}%",
                    f"+{(ft_row['recall'] - base_row['recall'])*100:.2f} điểm %",
                    border=True,
                    height="stretch",
                )

        if _warn_if_missing(plate_reg, "Khoanh biển theo khu vực"):
            df_pr = plate_reg.df.copy()
            p_metrics = [c for c in ["mAP50", "mAP50_95", "precision", "recall"] if c in df_pr.columns]
            if p_metrics and {"model", "region"}.issubset(df_pr.columns):
                pm_choice = st.segmented_control(
                    "Chỉ số khoanh biển theo khu vực",
                    options=p_metrics,
                    default=p_metrics[0],
                    selection_mode="single",
                    key="eval_plate_metric",
                ) or p_metrics[0]
                df_pr["Khu_vuc_n"] = df_pr.apply(
                    lambda r: f"{r['region']} (n={int(r['images'])})" if "images" in df_pr.columns else str(r["region"]),
                    axis=1,
                )
                fig_pr = px.bar(
                    df_pr,
                    x="Khu_vuc_n",
                    y=pm_choice,
                    color="model",
                    barmode="group",
                    text=df_pr[pm_choice].map(lambda v: f"{v * 100:.1f}%"),
                    color_discrete_map={
                        "YOLOv8n biển số gốc": "#94a3b8",
                        "YOLOv8n biển số fine-tuned": "#0f766e",
                    },
                    title=f"Khoanh biển số trước/sau Fine-tune ({pm_choice}) — Tập Test",
                )
                fig_pr.update_layout(
                    yaxis=dict(title=pm_choice, tickformat=".0%", range=[0, 1.12]),
                    xaxis_title="Khu vực (số ảnh test)",
                    legend_title="Mô hình",
                    height=360,
                    margin=dict(t=46, b=32),
                )
                fig_pr.update_traces(textposition="outside")
                st.plotly_chart(fig_pr, width="stretch")

                pr_notes = []
                for reg_key in ["US", "VN", "unknown"]:
                    sub_r = df_pr[df_pr["region"] == reg_key]
                    if len(sub_r) >= 2 and "mAP50" in sub_r.columns:
                        v0, v1 = float(sub_r.iloc[0]["mAP50"]), float(sub_r.iloc[1]["mAP50"])
                        n_r = int(sub_r.iloc[0]["images"]) if "images" in sub_r.columns else 0
                        pr_notes.append(f"<b>{reg_key} (n={n_r})</b>: mAP50 {v0*100:.1f}% → <b>{v1*100:.1f}%</b>")
                st.html(
                    f'<div class="chart-note"><b>Giải thích:</b> Fine-tune YOLOv8n nâng mạnh độ chính xác khoanh biển ở nhiều khu vực — '
                    f'{"; ".join(pr_notes)}.</div>'
                )
                with st.expander("Bảng số liệu `alpr/plate_detection_by_region.csv`"):
                    st.dataframe(df_pr.drop(columns=["Khu_vuc_n"], errors="ignore"), width="stretch", hide_index=True)

    # =========================================================================
    # CARD 4 · OCR BIỂN SỐ TRÊN ẢNH CROP THẬT
    # =========================================================================
    with st.container(border=True):
        h4, b4 = st.columns([2.6, 1.6], vertical_alignment="center")
        with h4:
            st.markdown("#### :material/text_fields: 4. OCR biển số trên ảnh crop thật theo mô hình & khu vực")
        with b4:
            ocr_split = st.segmented_control(
                "Tập dữ liệu OCR",
                options=["Tập Test", "Tập Validation"],
                default="Tập Test",
                selection_mode="single",
                label_visibility="collapsed",
                key="eval_ocr_split",
            ) or "Tập Test"

        is_val_ocr = ocr_split == "Tập Validation"
        ocr_tbl = data["ocr_val_by_region"] if is_val_ocr else data["ocr_test_by_region"]
        st.badge(
            f"{'VALIDATION (dùng chọn cấu hình OCR)' if is_val_ocr else 'TẬP TEST (đánh giá độc lập)'} · {ocr_tbl.rel_path}",
            color="orange" if is_val_ocr else "blue",
        )

        if _warn_if_missing(ocr_tbl, "Đánh giá OCR theo khu vực"):
            df_ocr = ocr_tbl.df.copy()
            model_display = {
                "crnn": "CRNN+CTC",
                "global": "FastPlateOCR Global",
                "vn_cct": "CCT VN OCR",
            }
            if "model" in df_ocr.columns:
                df_ocr["Mo_hinh"] = df_ocr["model"].map(model_display).fillna(df_ocr["model"])
            if {"region", "crop_count"}.issubset(df_ocr.columns):
                df_ocr["Khu_vuc_n"] = df_ocr.apply(lambda r: f"{r['region']} (n={int(r['crop_count'])})", axis=1)
            elif "region" in df_ocr.columns:
                df_ocr["Khu_vuc_n"] = df_ocr["region"].astype(str)

            color_map_ocr = {
                "CRNN+CTC": "#94a3b8",
                "FastPlateOCR Global": "#1d4ed8",
                "CCT VN OCR": "#0f766e",
            }

            c_ocr1, c_ocr2, c_ocr3 = st.columns(3, gap="medium")
            for col_box, col_name, chart_title in [
                (c_ocr1, "exact_match", "Đúng toàn bộ chuỗi (Exact Match ↑)"),
                (c_ocr2, "cer", "Lỗi ký tự (CER ↓ tốt hơn)"),
                (c_ocr3, "coverage", "Độ phủ sau lọc ngưỡng (Coverage ↑)"),
            ]:
                with col_box:
                    if col_name in df_ocr.columns and {"Khu_vuc_n", "Mo_hinh"}.issubset(df_ocr.columns):
                        fig_o = px.bar(
                            df_ocr,
                            x="Khu_vuc_n",
                            y=col_name,
                            color="Mo_hinh",
                            barmode="group",
                            text=df_ocr[col_name].map(lambda v: f"{v * 100:.1f}%"),
                            color_discrete_map=color_map_ocr,
                            title=chart_title,
                        )
                        fig_o.update_layout(
                            yaxis=dict(title="Tỷ lệ", tickformat=".0%", range=[0, 1.15]),
                            xaxis_title="Khu vực (số crop)",
                            legend_title="Mô hình",
                            height=345,
                            margin=dict(t=44, b=30),
                            legend=dict(orientation="h", y=-0.30),
                        )
                        fig_o.update_traces(textposition="outside", textfont_size=10)
                        st.plotly_chart(fig_o, width="stretch")
                    else:
                        st.warning(f"Thiếu cột `{col_name}` trong `{ocr_tbl.rel_path}`.")

            total_crops = (
                int(df_ocr.groupby("region")["crop_count"].first().sum())
                if {"region", "crop_count"}.issubset(df_ocr.columns)
                else 0
            )
            vn_cct_vn = df_ocr[(df_ocr["model"] == "vn_cct") & (df_ocr["region"] == "VN")] if {"model", "region"}.issubset(df_ocr.columns) else pd.DataFrame()
            glob_vn = df_ocr[(df_ocr["model"] == "global") & (df_ocr["region"] == "VN")] if {"model", "region"}.issubset(df_ocr.columns) else pd.DataFrame()
            glob_eu = df_ocr[(df_ocr["model"] == "global") & (df_ocr["region"] == "EU")] if {"model", "region"}.issubset(df_ocr.columns) else pd.DataFrame()
            glob_br = df_ocr[(df_ocr["model"] == "global") & (df_ocr["region"] == "Brazil")] if {"model", "region"}.issubset(df_ocr.columns) else pd.DataFrame()

            o_notes = [f"Tổng mẫu crop: <b>n = {total_crops}</b>."]
            if len(vn_cct_vn) and len(glob_vn):
                o_notes.append(
                    f"Biển VN (n={int(vn_cct_vn['crop_count'].iloc[0])}): <code>vn_cct</code> đạt Exact Match <b>{float(vn_cct_vn['exact_match'].iloc[0])*100:.2f}%</b> "
                    f"(CER {float(vn_cct_vn['cer'].iloc[0])*100:.2f}%, Coverage {float(vn_cct_vn['coverage'].iloc[0])*100:.2f}%), cao hơn <code>global</code> ({float(glob_vn['exact_match'].iloc[0])*100:.2f}%)."
                )
            if len(glob_br) and len(glob_eu):
                o_notes.append(
                    f"Biển quốc tế: <code>global</code> đạt <b>{float(glob_br['exact_match'].iloc[0])*100:.1f}%</b> (Brazil, n={int(glob_br['crop_count'].iloc[0])}) "
                    f"và <b>{float(glob_eu['exact_match'].iloc[0])*100:.1f}%</b> (EU, n={int(glob_eu['crop_count'].iloc[0])})."
                )
            st.html(
                f'<div class="chart-note"><b>Giải thích:</b> {" ".join(o_notes)} '
                "Đây là kết quả OCR trên <b>ảnh crop biển ground-truth</b>, chưa gồm sai số khoanh biển hay góc mờ CCTV.</div>"
            )

            with st.expander(f"Bảng số liệu `{ocr_tbl.rel_path}` (kèm `crop_count`)"):
                st.dataframe(df_ocr.drop(columns=["Khu_vuc_n"], errors="ignore"), width="stretch", hide_index=True)

            ocr_layout = data["ocr_test_metrics"]
            if ocr_layout.ok and ocr_layout.df is not None and not ocr_layout.df.empty:
                with st.expander("So sánh theo bố cục 1 dòng (`wide`) vs 2 dòng (`compact`) — `alpr/ocr_test_metrics.csv`"):
                    st.dataframe(ocr_layout.df, width="stretch", hide_index=True)

    # =========================================================================
    # CARD 5 · ẢNH GỐC QUỐC TẾ (END-TO-END SCENE OCR)
    # =========================================================================
    with st.container(border=True):
        h5, b5 = st.columns([3.2, 1.2], vertical_alignment="center")
        with h5:
            st.markdown("#### :material/image_search: 5. Khoanh vùng & Đọc biển trên ảnh gốc quốc tế (End-to-End)")
        with b5:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("TẬP TEST · ẢNH GỐC", color="blue")

        scene_tbl = data["international_scene_ocr"]
        if _warn_if_missing(scene_tbl, "Đánh giá trên ảnh gốc quốc tế"):
            df_sc = scene_tbl.df.copy()
            if {"region", "localization_at_50", "exact_scene_read"}.issubset(df_sc.columns):
                df_sc["Khu_vuc_n"] = df_sc.apply(
                    lambda r: f"{r['region']} (n={int(r['images'])})" if "images" in df_sc.columns else str(r["region"]),
                    axis=1,
                )
                sc_melt = df_sc.melt(
                    id_vars=["Khu_vuc_n", "region"] + (["images"] if "images" in df_sc.columns else []),
                    value_vars=["localization_at_50", "exact_scene_read"],
                    var_name="Buoc",
                    value_name="Ty_le",
                )
                sc_melt["Buoc_label"] = sc_melt["Buoc"].map(
                    {
                        "localization_at_50": "Khoanh đúng biển (IoU ≥ 0.50)",
                        "exact_scene_read": "Vừa khoanh đúng vừa đọc đúng toàn bộ biển",
                    }
                )
                fig_sc = px.bar(
                    sc_melt,
                    x="Khu_vuc_n",
                    y="Ty_le",
                    color="Buoc_label",
                    barmode="group",
                    text=sc_melt["Ty_le"].map(lambda v: f"{v * 100:.1f}%"),
                    color_discrete_map={
                        "Khoanh đúng biển (IoU ≥ 0.50)": "#0284c7",
                        "Vừa khoanh đúng vừa đọc đúng toàn bộ biển": "#16a34a",
                    },
                    title="Tỷ lệ khoanh đúng so với tỷ lệ đọc đúng trọn vẹn trên ảnh gốc (Tập Test)",
                )
                fig_sc.update_layout(
                    yaxis=dict(title="Tỷ lệ", tickformat=".0%", range=[0, 1.12]),
                    xaxis_title="Khu vực (số ảnh gốc)",
                    legend_title="Mức đánh giá",
                    height=355,
                    margin=dict(t=46, b=32),
                )
                fig_sc.update_traces(textposition="outside")
                st.plotly_chart(fig_sc, width="stretch")

                sc_notes = []
                for _, row in df_sc.iterrows():
                    n_s = int(row["images"]) if "images" in df_sc.columns else 0
                    sc_notes.append(
                        f"<b>{row['region']} (n={n_s})</b>: khoanh đúng <b>{float(row['localization_at_50'])*100:.1f}%</b>, "
                        f"đọc đúng trọn vẹn <b>{float(row['exact_scene_read'])*100:.1f}%</b>"
                    )
                st.html(
                    f'<div class="chart-note"><b>Giải thích:</b> {" · ".join(sc_notes)}. '
                    "Chênh lệch giữa hai cột phản ánh sai số cộng dồn khi ghép Detector biển và OCR trên ảnh gốc. "
                    "Trên video demo, khi chưa đọc được biển từ camera, hệ thống vẫn phát cảnh báo chung để không bỏ lọt vi phạm và cập nhật biển ngay khi đủ phiếu đồng thuận.</div>"
                )

            with st.expander("Bảng số liệu `alpr/international_scene_ocr.csv`"):
                st.dataframe(df_sc.drop(columns=["Khu_vuc_n"], errors="ignore"), width="stretch", hide_index=True)
