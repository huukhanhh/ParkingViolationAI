"""Responsive HTML5 Canvas polygon editor component for Streamlit (multi-zone aware)."""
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
    other_zones: list[dict[str, Any]] | None = None,
    key: str = "polygon_canvas",
) -> dict[str, Any] | None:
    """Render an interactive normalized [0,1] polygon editor directly over a video frame.

    `points` is the zone currently being edited. `other_zones` ([{name, points}]) are
    drawn dimmed behind it so users see every zone while editing one.
    """
    norm_points = [[float(p[0]), float(p[1])] for p in points]
    others = [
        {
            "name": str(z.get("name", "")),
            "points": [[float(p[0]), float(p[1])] for p in z.get("points", [])],
        }
        for z in (other_zones or [])
    ]
    return _polygon_canvas_func(
        imageDataUrl=image_data_url,
        imageWidth=int(image_width),
        imageHeight=int(image_height),
        points=norm_points,
        zoneName=str(zone_name),
        otherZones=others,
        revision=int(revision),
        previewMode=bool(preview_mode),
        key=key,
        default=None,
    )
