"""Split one sheet into drawing views and find the title block.

A sheet often holds several plans that reuse the same axis numbers. They are split
by the wall ink (thick strokes), not by every dimension line: dimension strings
bridge the white space and would glue the plans together. Two wall masses are the
same view when a shorter line (an axis) actually runs from one into the other, as
a courtyard does. A wide gap with nothing crossing it is a second view.

Coordinates are paper millimetres, y up, matching the drawing model.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .model import Drawing, Line

_CELL = 8.0
_THICK = 0.24  # mm; walls and heavy members, not dimension lines or hatch
_MIN_SEG = 6.0
_DILATE = 1


@dataclass
class View:
    index: int
    core: tuple[float, float, float, float]
    bbox: tuple[float, float, float, float]
    title: str = ""
    discipline: str = "其他/未知"
    sheet_type: str = "其他"
    scale: float | None = None
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "title": self.title,
            "bbox_mm": [round(v, 1) for v in self.bbox],
            "core_mm": [round(v, 1) for v in self.core],
            "discipline": self.discipline,
            "sheet_type": self.sheet_type,
            "scale": self.scale,
            "confidence": round(self.confidence, 3),
            "evidence": list(self.evidence),
        }


@dataclass
class SheetRegions:
    views: list[View]
    title_blocks: list[tuple[float, float, float, float]]

    def to_dict(self) -> dict:
        return {
            "views": [v.to_dict() for v in self.views],
            "title_blocks_mm": [[round(x, 1) for x in b] for b in self.title_blocks],
        }


def _box_of(cells: list[tuple[int, int]], cell: float) -> tuple[float, float, float, float]:
    xs = [i for i, _ in cells]
    ys = [j for _, j in cells]
    return (min(xs) * cell, min(ys) * cell, (max(xs) + 1) * cell, (max(ys) + 1) * cell)


def _gap(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    if dx == 0.0 and dy == 0.0:
        return 0.0
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap_1d(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _hits(box, a, b, pad: float = 2.0) -> bool:
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    sx0, sx1 = sorted((a[0], b[0]))
    sy0, sy1 = sorted((a[1], b[1]))
    if sx1 < x0 or sx0 > x1 or sy1 < y0 or sy0 > y1:
        return False
    for i in range(7):
        t = i / 6
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _on_border(a, b, w, h, margin: float = 5.0) -> bool:
    def side(p):
        return p[0] <= margin or p[1] <= margin or p[0] >= w - margin or p[1] >= h - margin
    return side(a) and side(b)


def _components(seeds: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    dil = set()
    for i, j in seeds:
        for di in range(-_DILATE, _DILATE + 1):
            for dj in range(-_DILATE, _DILATE + 1):
                dil.add((i + di, j + dj))
    seen: set[tuple[int, int]] = set()
    comps = []
    for start in dil:
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        cells = []
        while q:
            i, j = q.popleft()
            cells.append((i, j))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (i + di, j + dj)
                if nxt in dil and nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        comps.append(cells)
    return comps


def _union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[rb] = ra


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _segments(d: Drawing):
    w, h = d.width, d.height
    for s in d.shapes:
        width = s.style.width if s.stroke else 0.0
        for g in s.segs:
            if not isinstance(g, Line):
                continue
            a, b = g.a, g.b
            length = math.dist(a, b)
            if length < 1.0:
                continue
            yield a, b, length, width


def segment(d: Drawing) -> SheetRegions:
    """Views (one, when the sheet is a single plan) and title-block rectangles."""
    w, h = d.width or 1.0, d.height or 1.0
    seeds: set[tuple[int, int]] = set()
    bridges: list[tuple] = []
    glyph: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, length, width in _segments(d):
        if length < 2.5 and width < 0.3:
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            glyph[(int(mx // 10.0), int(my // 10.0))] += 1
        if _on_border(a, b, w, h):
            continue
        if width >= _THICK and length >= _MIN_SEG:
            steps = max(1, int(length / (_CELL * 0.75)))
            for i in range(steps + 1):
                t = i / steps
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                if 2 < x < w - 2 and 2 < y < h - 2:
                    seeds.add((int(x // _CELL), int(y // _CELL)))
        if length >= 20.0 and length < 0.45 * max(w, h):
            bridges.append((a, b))

    raw = []
    for cells in _components(seeds):
        if len(cells) < 12:
            continue
        box = _box_of(cells, _CELL)
        if _area(box) < 1500 or min(box[2] - box[0], box[3] - box[1]) < 24:
            continue
        raw.append(box)
    if not raw:
        return SheetRegions(_single(d), _title_blocks(d, glyph, []))

    parent = list(range(len(raw)))
    for i in range(len(raw)):
        for j in range(i + 1, len(raw)):
            if any(_hits(raw[i], a, b) and _hits(raw[j], a, b) for a, b in bridges):
                _union(parent, i, j)
                continue
            if _gap(raw[i], raw[j]) < 36:
                ox = _overlap_1d(raw[i][0], raw[i][2], raw[j][0], raw[j][2])
                oy = _overlap_1d(raw[i][1], raw[i][3], raw[j][1], raw[j][3])
                smaller = min(_area(raw[i]), _area(raw[j]))
                if ox > 20 or oy > 20 or smaller < 20000:
                    _union(parent, i, j)
    groups: dict[int, list] = defaultdict(list)
    for i, box in enumerate(raw):
        groups[_find(parent, i)].append(box)
    merged = []
    for boxes in groups.values():
        merged.append((
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        ))
    # A stair or a toilet core next to a plan is part of that plan.
    merged.sort(key=_area, reverse=True)
    kept: list[tuple[float, float, float, float]] = []
    for box in merged:
        if kept and _area(box) < 15000 and min(_gap(box, k) for k in kept) < 80:
            host = min(range(len(kept)), key=lambda i: _gap(box, kept[i]))
            k = kept[host]
            kept[host] = (min(k[0], box[0]), min(k[1], box[1]), max(k[2], box[2]), max(k[3], box[3]))
            continue
        if _area(box) < 8000 and min(box[2] - box[0], box[3] - box[1]) < 70:
            continue
        kept.append(box)
    kept = _drop_corner_tables(kept, w, h)
    if not kept:
        return SheetRegions(_single(d), _title_blocks(d, glyph, []))
    if len(kept) == 1:
        views = _as_views(kept, w, h)
    else:
        views = _as_views(kept, w, h)
    titles = _title_blocks(d, glyph, [v.core for v in views])
    return SheetRegions(views, titles)


def _in_corner(box, w, h) -> bool:
    near_x = box[0] <= 0.1 * w or box[2] >= 0.9 * w
    near_y = box[1] <= 0.14 * h or box[3] >= 0.86 * h
    return near_x and near_y


def _drop_corner_tables(boxes, w, h):
    """A thick-lined title block in the corner is not a second plan."""
    if len(boxes) < 2:
        return boxes
    biggest = max(boxes, key=_area)
    big = _area(biggest)
    kept = []
    for box in boxes:
        small = _area(box) < 0.18 * big
        if box != biggest and small and _in_corner(box, w, h):
            continue
        kept.append(box)
    return kept or [biggest]


def _single(d: Drawing) -> list[View]:
    xs, ys = [], []
    for s in d.shapes:
        b = s.bbox()
        if b[2] - b[0] > d.width * 0.9 and b[3] - b[1] > d.height * 0.9:
            continue
        xs += [b[0], b[2]]
        ys += [b[1], b[3]]
    if not xs:
        box = (0.0, 0.0, d.width, d.height)
    else:
        box = (min(xs), min(ys), max(xs), max(ys))
    return [View(1, box, _inset_page(box, d.width, d.height, 0))]


def _as_views(boxes, w, h) -> list[View]:
    expanded = [_expand(i, b, boxes, w, h) for i, b in enumerate(boxes)]
    order = sorted(range(len(boxes)), key=lambda i: (-boxes[i][1], boxes[i][0]))
    views = []
    for n, i in enumerate(order, start=1):
        views.append(View(n, boxes[i], expanded[i]))
    return views


def _expand(i, box, boxes, w, h, margin: float = 42.0):
    x0, y0, x1, y1 = box
    x0 -= margin
    y0 -= margin
    x1 += margin
    y1 += margin
    for j, other in enumerate(boxes):
        if i == j:
            continue
        y_over = _overlap_1d(box[1], box[3], other[1], other[3]) > 10
        x_over = _overlap_1d(box[0], box[2], other[0], other[2]) > 10
        if other[0] >= box[2] and y_over:
            x1 = min(x1, (box[2] + other[0]) / 2 - 1)
        if other[2] <= box[0] and y_over:
            x0 = max(x0, (box[0] + other[2]) / 2 + 1)
        if other[1] >= box[3] and x_over:
            y1 = min(y1, (box[3] + other[1]) / 2 - 1)
        if other[3] <= box[1] and x_over:
            y0 = max(y0, (box[1] + other[3]) / 2 + 1)
    return _inset_page((x0, y0, x1, y1), w, h, 1.0)


def _inset_page(box, w, h, pad):
    return (
        max(pad, box[0]), max(pad, box[1]),
        min(w - pad, box[2]), min(h - pad, box[3]),
    )


def _title_blocks(d: Drawing, glyph: dict[tuple[int, int], int], cores) -> list[tuple[float, float, float, float]]:
    """A corner rectangle of lettering that is not inside a plan."""
    cells = {c for c, n in glyph.items() if n >= 8}
    if not cells:
        return []
    seen: set[tuple[int, int]] = set()
    clusters = []
    for start in cells:
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        group = []
        while q:
            i, j = q.popleft()
            group.append((i, j))
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    nxt = (i + di, j + dj)
                    if nxt in cells and nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
        clusters.append(group)
    w, h = d.width or 1.0, d.height or 1.0
    found = []
    for group in clusters:
        if len(group) < 6:
            continue
        box = _box_of(group, 10.0)
        bw, bh = box[2] - box[0], box[3] - box[1]
        if bw < 40 or bh < 18 or _area(box) > 0.22 * w * h:
            continue
        if bw / max(bh, 1) > 12 or bh / max(bw, 1) > 8:
            continue
        # Lettering of the plan itself sits on the wall core; a title block does not.
        overlap = 0.0
        for core in cores:
            ox = _overlap_1d(box[0], box[2], core[0], core[2])
            oy = _overlap_1d(box[1], box[3], core[1], core[3])
            overlap += ox * oy
        if overlap > 0.45 * _area(box):
            continue
        # Prefer the margin of the sheet: title blocks are not floating in the middle.
        edge = min(box[0], box[1], w - box[2], h - box[3])
        if edge > 0.22 * min(w, h) and overlap > 0:
            continue
        found.append(box)
    found.sort(key=lambda b: -_area(b))
    return found[:3]


def assign_view(point, views: list[View]) -> int | None:
    """Index of the view whose bbox holds `point`, or None."""
    hits = [
        v for v in views
        if v.bbox[0] <= point[0] <= v.bbox[2] and v.bbox[1] <= point[1] <= v.bbox[3]
    ]
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0].index
    return min(hits, key=lambda v: _area(v.bbox)).index
