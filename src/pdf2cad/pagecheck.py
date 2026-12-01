"""Classify a PDF page before conversion.

Categories, borrowed from the usual CAD-redraw pre-check:

- usable-vector: linework that can be turned into CAD geometry
- mixed-vector-raster: usable linework plus raster images (images are not embedded)
- raster-only: scans or pictures, no vector linework
- page-frame-only: a sheet border and nothing drawn inside it
- unsupported-vector-only: paths that are not lines, rectangles or text
- text-only: text and no geometry
- empty: nothing

`refuse` is set for pages that cannot produce a drawing. Mixed pages are converted
with a warning. Counts are always reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pymupdf

PT = 25.4 / 72.0

CATEGORIES = (
    "usable-vector",
    "mixed-vector-raster",
    "raster-only",
    "page-frame-only",
    "unsupported-vector-only",
    "text-only",
    "empty",
)

# Hard stop: there is nothing a CAD conversion can honestly rebuild.
REFUSE = {"empty", "raster-only", "page-frame-only", "unsupported-vector-only"}

_EMPTY_MSG = "这一页没有矢量路径或文字对象，可能是扫描件或图片，无法转换。"


@dataclass
class PageCheck:
    category: str
    counts: dict
    refuse: bool
    warnings: list[str] = field(default_factory=list)
    losses: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "counts": self.counts,
            "refuse": self.refuse,
            "warnings": list(self.warnings),
            "losses": list(self.losses),
        }


def _near_border(x0: float, y0: float, x1: float, y1: float, w: float, h: float, tol: float) -> bool:
    return min(x0, y0, w - x1, h - y1) <= tol


def classify_page(page: pymupdf.Page) -> PageCheck:
    """Count vector items, text, images and the sheet frame, then name the page."""
    w = float(page.rect.width)
    h = float(page.rect.height)
    tol = max(6.0, 0.012 * max(w, h))  # points; about 2 mm, more on a sloppy frame
    paths = lines = curves = rects = other = 0
    usable = 0  # line or rectangle items that are not the sheet border
    frame_lines = 0
    long_interior = 0.0
    for d in page.get_drawings():
        typ = d.get("type") or ""
        if typ not in ("s", "f", "fs"):
            other += 1
            continue
        paths += 1
        for it in d["items"]:
            op = it[0]
            if op == "l":
                lines += 1
                a, b = it[1], it[2]
                length = math.hypot(b.x - a.x, b.y - a.y)
                x0, x1 = sorted((a.x, b.x))
                y0, y1 = sorted((a.y, b.y))
                on_frame = length > 0.55 * max(w, h) and _near_border(x0, y0, x1, y1, w, h, tol * 2)
                if on_frame:
                    frame_lines += 1
                elif length > 2.0:  # points; ignore specks
                    usable += 1
                    long_interior += length
            elif op == "c":
                curves += 1
                # A curve that is almost straight still counts as usable linework.
                p0, p3 = it[1], it[4]
                if math.hypot(p3.x - p0.x, p3.y - p0.y) > 2.0:
                    usable += 1
            elif op in ("re", "qu"):
                rects += 1
                r = it[1].rect if op == "qu" else it[1]
                rw, rh = float(r.width), float(r.height)
                span = max(rw, rh)
                on_frame = span > 0.7 * max(w, h) and _near_border(r.x0, r.y0, r.x1, r.y1, w, h, tol * 3)
                if on_frame and min(rw, rh) > 0.7 * min(w, h):
                    frame_lines += 4
                elif span > 2.0:
                    usable += 1
                    long_interior += span
            else:
                other += 1
    text = page.get_text("text") or ""
    text_chars = len("".join(text.split()))
    images = len(page.get_images() or [])
    counts = {
        "vector_paths": paths,
        "line_items": lines,
        "curve_items": curves,
        "rect_items": rects,
        "other_items": other,
        "usable_items": usable,
        "frame_items": frame_lines,
        "text_chars": text_chars,
        "images": images,
    }
    has_vector = paths > 0
    has_usable = usable >= 6
    has_text = text_chars >= 2
    has_image = images > 0
    frame_only = (
        frame_lines >= 4
        and not has_usable
        and not has_text
        and long_interior * PT < 30.0
    )
    unsupported = has_vector and not has_usable and not has_text and curves + other > 0 and lines + rects <= frame_lines

    if not has_vector and not has_text and not has_image:
        category = "empty"
    elif not has_vector and not has_text and has_image:
        category = "raster-only"
    elif not has_vector and has_text:
        category = "text-only"
    elif frame_only and not has_image:
        category = "page-frame-only"
    elif unsupported and not has_image:
        category = "unsupported-vector-only"
    elif (has_usable or has_vector) and has_image:
        category = "mixed-vector-raster"
    elif has_usable or has_vector:
        category = "usable-vector"
    elif has_text:
        category = "text-only"
    else:
        category = "empty"

    warnings: list[str] = []
    losses: list[str] = []
    if category in ("empty", "raster-only"):
        warnings.append(_EMPTY_MSG)
    elif category == "page-frame-only":
        warnings.append("这一页只有图框，没有可转换的图纸内容。")
    elif category == "unsupported-vector-only":
        warnings.append("这一页的矢量内容不能当成 CAD 图线（没有可用的直线、矩形或文字）。")
    elif category == "text-only":
        warnings.append("这一页只有文字，没有可校正的图线。")
    elif category == "mixed-vector-raster":
        warnings.append("页面含有位图图片，图片内容不会被转换。")
        losses.append(f"位图未嵌入（{images} 张）")
    if frame_lines and category not in ("empty", "raster-only", "text-only"):
        losses.append(f"图框未还原为图框块，外框线段仍保留（{frame_lines} 条）")
    if category == "usable-vector" and has_image:
        losses.append(f"位图未嵌入（{images} 张）")
    check = PageCheck(
        category=category,
        counts=counts,
        refuse=category in REFUSE,
        warnings=warnings,
        losses=losses,
    )
    return check
