"""Responsive HTML5 Canvas polygon editor component for Streamlit."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_polygon_canvas_func = components.declare_component(
    "parkingai_polygon_canvas",
    path=str(_COMPONENT_DIR),
)


def polygon_canvas(
    *,
    image_data_url: str,
    image_width: int,
    image_height: int,
    points: list[tuple[float, float]] | list[list[float]],
    zone_name: str,
    revision: int,
    preview_mode: bool = False,
    key: str = "polygon_canvas",
) -> dict[str, Any] | None:
    """Render an interactive normalized [0,1] polygon editor directly over a video frame."""
    norm_points = [[float(p[0]), float(p[1])] for p in points]
    return _polygon_canvas_func(
        imageDataUrl=image_data_url,
        imageWidth=int(image_width),
        imageHeight=int(image_height),
        points=norm_points,
        zoneName=str(zone_name),
        revision=int(revision),
        previewMode=bool(preview_mode),
        key=key,
        default=None,
    )
