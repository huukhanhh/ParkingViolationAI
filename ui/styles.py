"""Refined card-oriented CSS helpers for ParkingAI."""
from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
  .hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 58%, #0f766e 100%);
    color: #f8fafc;
    padding: 1.15rem 1.45rem;
    border-radius: 14px;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.12);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .hero-header h1 {
    margin: 0;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #ffffff;
    line-height: 1.25;
  }
  .hero-header p {
    margin: 0.3rem 0 0 0;
    font-size: 0.88rem;
    color: #cbd5e1;
  }
  .hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.14);
    color: #f8fafc;
    border: 1px solid rgba(255, 255, 255, 0.22);
  }
  .hero-pill.ok { background: rgba(16, 185, 129, 0.24); border-color: rgba(52, 211, 153, 0.45); }
  .hero-pill.warn { background: rgba(245, 158, 11, 0.26); border-color: rgba(251, 191, 36, 0.5); }
  .hero-pill.err { background: rgba(239, 68, 68, 0.28); border-color: rgba(248, 113, 113, 0.5); }

  .stepper {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin: 0.25rem 0 1rem 0;
  }
  .step-item {
    border: 1px solid #dce3ee;
    border-radius: 10px;
    padding: 9px 10px;
    background: #ffffff;
    font-size: 0.84rem;
    font-weight: 600;
    color: #64748b;
    text-align: center;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .step-item.done {
    background: #ecfdf5;
    border-color: #34d399;
    color: #065f46;
  }
  .step-item.active {
    background: #eff6ff;
    border-color: #2563eb;
    color: #1d4ed8;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14);
  }

  .card-title-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.55rem;
  }
  .card-title-text {
    font-size: 1.06rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
  }
  .card-subtitle-text {
    font-size: 0.84rem;
    color: #64748b;
    margin: 0 0 0.6rem 0;
  }

  .alert-banner {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 8px;
    color: #7f1d1d;
  }
  .alert-banner-title {
    font-weight: 700;
    font-size: 0.96rem;
    margin-bottom: 4px;
    color: #991b1b;
  }
  .alert-banner-msg {
    font-size: 0.91rem;
    color: #7f1d1d;
    margin-bottom: 6px;
    line-height: 1.4;
  }
  .alert-banner-meta {
    font-size: 0.82rem;
    color: #991b1b;
    opacity: 0.92;
  }
  .plate-notice {
    margin-top: 7px;
    padding: 7px 10px;
    border-radius: 7px;
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #92400e;
    font-size: 0.83rem;
    font-weight: 500;
  }

  .legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    font-size: 0.82rem;
    color: #475569;
  }
  .dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }

  .chart-note {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #1d4ed8;
    padding: 10px 14px;
    border-radius: 0 9px 9px 0;
    font-size: 0.88rem;
    color: #1e293b;
    margin-top: 6px;
    line-height: 1.48;
  }

  @media (max-width: 768px) {
    .stepper { grid-template-columns: 1fr; }
  }
</style>
"""


def inject_styles() -> None:
    st.html(CUSTOM_CSS)


def render_stepper(
    has_video: bool,
    has_valid_polygon: bool,
    has_run: bool,
    has_events: bool,
) -> None:
    steps = [
        ("1. Nạp video", "done" if has_video else "active"),
        ("2. Vẽ vùng cấm", "done" if has_valid_polygon else ("active" if has_video else "pending")),
        ("3. OCR & Âm thanh", "done" if (has_video and has_valid_polygon) else "pending"),
        ("4. Chạy giám sát", "done" if has_run else ("active" if (has_video and has_valid_polygon) else "pending")),
        ("5. Sự kiện & Bằng chứng", "done" if has_events else ("active" if has_run else "pending")),
    ]
    items_html = "".join(
        f'<div class="step-item {cls}">{"✓ " if cls == "done" else ""}{label}</div>'
        for label, cls in steps
    )
    st.html(f'<div class="stepper">{items_html}</div>')
