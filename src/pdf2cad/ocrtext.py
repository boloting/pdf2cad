"""Turn text that was exported as strokes or filled outlines back into TEXT, using OCR.

Only small shapes are rendered (glyphs are small; walls, axes and frames are not), so
the recognizer sees little besides the lettering.  Each detected line of text is mapped
back to the shapes inside its box, which are then replaced by one TEXT.  A piece of
lettering that appears many times is drawn identically every time, so identical runs
vote on a common reading, which fixes most single misreadings.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Callable

from .dims import _stroke_axis
from .model import Drawing, Line, Shape, TextItem
from .spatial import Grid

PX = 14.0  # render resolution, pixels per paper millimetre
TILE = 2400  # tile size in pixels
OVERLAP = 25.0  # tile overlap in millimetres; longer lines are read from the tile that holds them
MAX_GLYPH = 12.0
MIN_GLYPH = 0.3
MIN_SCORE = 0.6
REVIEW_SCORE = 0.85
CJK = re.compile(r"[\u3400-\u9fff]")
MEANINGFUL = re.compile(r"[0-9A-Za-z\u3400-\u9fff]")
# Material / spacing notes: keep these on the callout path, not as dimension digits.
CALLOUT_MARK = re.compile(r"[@＠ØΦφ⌀]|[×xX*]")
SYMBOLS = set("十一二丨|+-—_=口〇○()[]{}<>/\\.·、，,:：;；'\"`~^*#×xX冏囧。．")
EDGE_JUNK = "[]|丨+十。．冏囧"
# Misreadings that recur with CAD lettering, and the reading meant in a building drawing.
CORRECTIONS = [
    (re.compile(r"至项"), "至顶"),
    (re.compile(r"项板"), "顶板"),
    (re.compile(r"(?<![A-Za-z])(F?M)Z(?=\d)"), r"\1乙"),
    (re.compile(r"(?<![A-Za-z])(F?M)[甲申由](?=\d)"), r"\1甲"),
    (re.compile(r"[再而币西](?=水管|水斗|水口)"), "雨"),
    (re.compile(r"羊见"), "详见"),
    (re.compile(r"留润"), "留洞"),
    (re.compile(r"见留洞?图"), "见图"),
    (re.compile(r"(?<=[\u4e00-\u9fff])问"), "间"),
    # Spacing mark and diameter: OCR often swaps these for lookalikes.
    (re.compile(r"[＠©Ⓡ®]"), "@"),
    # Φ/Ø drawn as a stroked circle is read as a leading "0", "p" or "中":
    # 08钢筋, 08 钢筋, 050X3钢管, p50X3不锈钢管, 06铁脚180长.
    (re.compile(
        r"(?<![0-9A-Za-z.ØΦφ⌀])[0pP中]\s?(\d{1,3}(?:\.\d)?)\s?"
        r"(?=(?:[Xx×*]\d)|钢筋|不锈钢|钢管|圆钢|螺纹|箍筋|盘圆|铁脚|扁铁|镀锌|钢板|套管)"
    ), r"Φ\1"),
    (re.compile(r"(?<=[\d.])[OoQ]+(?=[^A-Za-z]|[Mm](?![a-z])|$)"), lambda m: "0" * len(m.group(0))),
    (re.compile(r"^[Il|](?=CH=)"), ""),
]

_engine = None


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


@dataclass
class Found:
    text: str
    score: float
    shapes: list[Shape]
    vertical: bool
    x0: float  # glyph extent in the reading frame (mm)
    y0: float
    x1: float
    y1: float


def _to_frame(p, vertical: bool):
    """Page mm -> reading frame: x along the text, y towards the glyph tops."""
    return (p[1], -p[0]) if vertical else (p[0], p[1])


def _from_frame(q, vertical: bool):
    return (-q[1], q[0]) if vertical else (q[0], q[1])


def _frame_bbox(s: Shape, vertical: bool):
    pts = [_to_frame(p, vertical) for p in s.points()]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _render(shapes: list[Shape], box, vertical: bool):
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = box
    w, h = max(1, int((x1 - x0) * PX)), max(1, int((y1 - y0) * PX))
    img = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(img)

    def tp(p):
        q = _to_frame(p, vertical)
        return ((q[0] - x0) * PX, (y1 - q[1]) * PX)

    # Outlined glyphs come as separate contours; a contour inside another is a hole (even-odd).
    fills = sorted((s for s in shapes if s.fill is not None and len(s.points()) > 2),
                   key=lambda s: -_area(s.bbox()))
    seen: Grid[tuple] = Grid(5.0)
    for s in fills:
        b = s.bbox()
        depth = sum(1 for o in seen.query(b)
                    if o[0] <= b[0] and o[1] <= b[1] and o[2] >= b[2] and o[3] >= b[3] and o != b)
        seen.insert(b, b)
        dr.polygon([tp(p) for p in s.points()], fill=255 if depth % 2 else 0)
    for s in shapes:
        pts = [tp(p) for p in s.points()]
        if s.stroke and len(pts) > 1:
            if s.closed:
                pts = pts + [pts[0]]
            dr.line(pts, fill=0, width=max(1, round(s.style.width * PX)))
    return img


def _candidates(d: Drawing, consumed: set[int]) -> list[Shape]:
    out = []
    for s in d.shapes:
        if s.id in consumed:
            continue
        b = s.bbox()
        size = max(b[2] - b[0], b[3] - b[1])
        if size > MAX_GLYPH:
            continue
        # Tiny fills are stipple dots; tiny strokes are full stops and decimal points.
        if size < MIN_GLYPH and (s.fill is not None or not s.stroke):
            continue
        if s.is_single_line and size > 8.0:
            continue
        out.append(s)
    return out


def _plausible(text: str, score: float) -> bool:
    if score < MIN_SCORE or not MEANINGFUL.search(text):
        return False
    if all(ch in SYMBOLS or ch.isspace() for ch in text):
        return False  # "+" planting marks read as 十, dashes as 一, and so on
    if len(text) == 1 and text.isascii() and text.isalpha() and score < 0.95:
        return False
    return True


class _Frame:
    """Candidate shapes indexed in one reading orientation."""

    def __init__(self, cands: list[Shape], vertical: bool, all_shapes: list[Shape], eng=None) -> None:
        self.vertical = vertical
        self.eng = eng
        self.boxes = {s.id: _frame_bbox(s, vertical) for s in cands}
        self.by_id = {s.id: s for s in cands}
        self.grid: Grid[int] = Grid(10.0)
        for sid, b in self.boxes.items():
            self.grid.insert(b, sid)
        # Segments across the reading direction: table cell borders that split a line of text.
        self.walls: list[tuple[float, float, float]] = []
        self.wall_grid: Grid[int] = Grid(10.0)
        for sh in all_shapes:
            for g in sh.segs:
                if not isinstance(g, Line):
                    continue
                p, q = _to_frame(g.start(), vertical), _to_frame(g.end(), vertical)
                dy = abs(q[1] - p[1])
                if dy >= 1.5 and abs(q[0] - p[0]) <= 0.03 * dy:
                    x, ya, yb = (p[0] + q[0]) / 2, min(p[1], q[1]), max(p[1], q[1])
                    self.wall_grid.insert((x, ya, x, yb), len(self.walls))
                    self.walls.append((x, ya, yb))

    def walls_across(self, x0: float, y0: float, x1: float, y1: float, max_len: float) -> list[float]:
        """x of borders crossing the whole text height strictly inside (x0, x1)."""
        slack = 0.1 * (y1 - y0)
        out = set()
        for i in self.wall_grid.query((x0, y0, x1, y1)):
            x, ya, yb = self.walls[i]
            if x0 < x < x1 and ya <= y0 - slack and yb >= y1 + slack and yb - ya <= max_len:
                out.add(round(x, 2))
        return sorted(out)

    def inside(self, region, exclude: set[int]) -> list[Shape]:
        x0, y0, x1, y1 = region
        out = []
        for sid in self.grid.query(region):
            b = self.boxes[sid]
            if sid not in exclude and b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1:
                out.append(self.by_id[sid])
        return out

    def glyphs(self, box, exclude: set[int]) -> list[Shape]:
        pad = 0.25
        bx0, by0, bx1, by1 = box
        gs = self.inside((bx0 - pad, by0 - pad, bx1 + pad, by1 + pad), exclude)
        if not gs:
            return []
        # Table borders and leader lines that cross the box are not part of the text.
        shaped = [s for s in gs if not s.is_single_line]
        ref = max((self.boxes[s.id][3] - self.boxes[s.id][1] for s in shaped), default=by1 - by0)
        keep = []
        for s in gs:
            if s.is_single_line:
                b = self.boxes[s.id]
                if max(b[2] - b[0], b[3] - b[1]) > 1.15 * ref:
                    continue
            keep.append(s)
        return keep


def _read(eng, frame: _Frame, region, exclude: set[int]):
    """OCR the candidate shapes inside region; yields (text, score, box) in frame mm."""
    import numpy as np

    shapes = frame.inside(region, exclude)
    if not shapes:
        return
    x0, y0, x1, y1 = region
    img = _render(shapes, region, frame.vertical)
    res, _ = eng(np.array(img.convert("RGB")))
    for quad, text, score in res or []:
        qx = [x0 + p[0] / PX for p in quad]
        qy = [y1 - p[1] / PX for p in quad]
        yield text.strip(), float(score), (min(qx), min(qy), max(qx), max(qy))


def clean(text: str) -> str:
    text = text.strip().strip(EDGE_JUNK).strip()
    for pat, rep in CORRECTIONS:
        text = pat.sub(rep, text)
    return text


def _split(found: list[Found], frame: _Frame, glyphs: list[Shape], cuts: list[float], claimed: set[int]) -> bool:
    """Read each piece of a line of text between table borders on its own."""
    edges = [-math.inf, *cuts, math.inf]
    ok = False
    for lo, hi in zip(edges, edges[1:]):
        part = [s for s in glyphs if frame.boxes[s.id][0] >= lo and frame.boxes[s.id][2] <= hi]
        if not part:
            continue
        bs = [frame.boxes[s.id] for s in part]
        x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
        x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
        pad = max(1.0, 0.8 * (y1 - y0))
        region = (max(lo + 0.05, x0 - pad), y0 - pad, min(hi - 0.05, x1 + pad), y1 + pad)
        for text, score, box in _read(frame.eng, frame, region, claimed):
            ok |= _accept(found, frame, text, score, box, claimed, split=False)
    return ok


def _trim_ends(frame: _Frame, glyphs: list[Shape], bs: list[tuple], text: str):
    """Drop arrowheads and ticks set apart at either end of a line of text: low, and spaced off."""
    h = max(b[3] for b in bs) - min(b[1] for b in bs)
    order = sorted(glyphs, key=lambda s: frame.boxes[s.id][0])
    clusters: list[list[Shape]] = []
    right = None
    for s in order:
        b = frame.boxes[s.id]
        if clusters and b[0] - right <= 0.6 * h:
            clusters[-1].append(s)
            right = max(right, b[2])
        else:
            clusters.append([s])
            right = b[2]

    def low(c):
        return all(frame.boxes[s.id][3] - frame.boxes[s.id][1] < 0.5 * h for s in c)

    while len(clusters) > 1 and low(clusters[0]) and not text.startswith(("-", "−", "±", "+")):
        clusters.pop(0)
    while len(clusters) > 1 and low(clusters[-1]) and text[-1:].isalnum() | bool(CJK.search(text[-1:])):
        clusters.pop()
    kept = [s for c in clusters for s in c]
    if len(kept) == len(glyphs):
        return glyphs, bs
    ids = {s.id for s in kept}
    return kept, [b for s, b in zip(glyphs, [frame.boxes[g.id] for g in glyphs]) if s.id in ids] or bs


def _accept(found: list[Found], frame: _Frame, text: str, score: float, box, claimed: set[int],
            split: bool = True) -> bool:
    text = clean(text)
    glyphs = frame.glyphs(box, claimed)
    if not glyphs:
        return False
    if split and frame.eng is not None and len(text) > 1:
        bs = [frame.boxes[s.id] for s in glyphs]
        gx0, gy0 = min(b[0] for b in bs), min(b[1] for b in bs)
        gx1, gy1 = max(b[2] for b in bs), max(b[3] for b in bs)
        h = gy1 - gy0
        cuts = [x for x in frame.walls_across(gx0, gy0, gx1, gy1, 6.0 * h)
                if not any(b[0] - 0.05 * h < x < b[2] + 0.05 * h for b in bs)]
        if cuts:
            return _split(found, frame, glyphs, cuts, claimed)
    if not _plausible(text, score):
        return False
    # Ticks or symbols caught in the box would inflate the text height: keep glyph-sized shapes.
    core = [s for s in glyphs if not s.is_single_line and _stroke_axis(s) is None]
    if len(core) >= 2:
        cb = [frame.boxes[s.id] for s in core]
        cy0, cy1 = min(b[1] for b in cb), max(b[3] for b in cb)
        slack = 0.15 * (cy1 - cy0)
        ids = {s.id for s in core}
        glyphs = core + [s for s in glyphs if s.id not in ids
                         and frame.boxes[s.id][1] >= cy0 - slack and frame.boxes[s.id][3] <= cy1 + slack]
        bs = cb
    else:
        bs = [frame.boxes[s.id] for s in glyphs]
    glyphs, bs = _trim_ends(frame, glyphs, bs, text)
    gx0, gy0 = min(b[0] for b in bs), min(b[1] for b in bs)
    gx1, gy1 = max(b[2] for b in bs), max(b[3] for b in bs)
    if gy1 - gy0 < 0.8:
        return False
    claimed.update(s.id for s in glyphs)
    found.append(Found(text, score, glyphs, frame.vertical, gx0, gy0, gx1, gy1))
    return True


def _horizontal_pass(eng, frame: _Frame, claimed: set[int], progress, p0: float, p1: float):
    found: list[Found] = []
    upright: list[tuple] = []
    cut: list[tuple] = []
    bs = frame.boxes.values()
    X0, Y0 = min(b[0] for b in bs), min(b[1] for b in bs)
    X1, Y1 = max(b[2] for b in bs), max(b[3] for b in bs)
    span = TILE / PX
    step = span - OVERLAP
    tiles = [(x, y, x + span, y + span)
             for y in _frange(Y0, Y1, step) for x in _frange(X0, X1, step)]
    for ti, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        if progress:
            progress(p0 + (p1 - p0) * ti / max(1, len(tiles)))
        for text, score, (bx0, by0, bx1, by1) in _read(eng, frame, (tx0, ty0, tx1, ty1), claimed):
            m = 1.0
            if ((bx0 < tx0 + m and tx0 > X0) or (by0 < ty0 + m and ty0 > Y0)
                    or (bx1 > tx1 - m and tx1 < X1) or (by1 > ty1 - m and ty1 < Y1)):
                cut.append((bx0, by0, bx1, by1))
                continue
            if (by1 - by0) > 1.5 * (bx1 - bx0):
                upright.append((bx0, by0, bx1, by1))  # text set at 90°: read it turned
                if len(text) > 1:
                    continue
            _accept(found, frame, text, score, (bx0, by0, bx1, by1), claimed)
    # Lines cut by a tile edge: read the joined pieces once more as a whole.
    for bx0, by0, bx1, by1 in _merge_boxes(cut):
        region = (bx0 - 3, by0 - 1.5, bx1 + 3, by1 + 1.5)
        for text, score, box in _read(eng, frame, region, claimed):
            if (box[3] - box[1]) <= 1.5 * (box[2] - box[0]) or len(text) == 1:
                _accept(found, frame, text, score, box, claimed)
    return found, upright


def _sideways_pieces(frame: _Frame, found: list[Found], upright: list[tuple], claimed: set[int]) -> list[Found]:
    """Drop short numbers read across a column of glyphs set at 90° ("00" out of a vertical "8400").

    Their glyphs go back to the vertical pass, which reads the whole column turned.
    """
    def short(f: Found) -> bool:
        return bool(re.fullmatch(r"\d{1,2}", f.text)) and f.y1 - f.y0 > 0

    loose = {s.id for f in found if short(f) for s in f.shapes}
    dropped: set[int] = set()
    keep: list[Found] = []
    for f in found:
        if not short(f):
            keep.append(f)
            continue
        if any(s.id in dropped for s in f.shapes):
            continue
        h = f.y1 - f.y0
        w = f.x1 - f.x0
        lim = 1.6 * max(h, w)
        gap = 0.3 * max(h, w)

        def glyph(sid: int) -> bool:
            # Glyphs turned 90° in one column all span the column's width.
            b = frame.boxes[sid]
            across = min(b[2], f.x1) - max(b[0], f.x0)
            return (b[3] - b[1] <= lim and 0.8 * w <= b[2] - b[0] <= 1.25 * w and across >= 0.8 * w
                    and not frame.by_id[sid].is_single_line)

        own = {s.id for s in f.shapes}
        col = set(own)
        todo = list(col)
        while todo:
            b = frame.boxes[todo.pop()]
            for o in frame.grid.query((b[0] - gap, b[1] - gap, b[2] + gap, b[3] + gap)):
                if o in col or not glyph(o) or (o in claimed and o not in loose):
                    continue
                ob = frame.boxes[o]
                if ob[0] <= b[2] + gap and ob[2] >= b[0] - gap and ob[1] <= b[3] + gap and ob[3] >= b[1] - gap:
                    col.add(o)
                    todo.append(o)
        bs = [frame.boxes[i] for i in col]
        x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
        x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
        if len(col) > len(f.shapes) and y1 - y0 > 2.0 * (x1 - x0) and y1 - y0 > 2.0 * h:
            dropped |= col & loose
            upright.append((x0, y0, x1, y1))
        else:
            keep.append(f)
    def in_column(f: Found) -> bool:
        a = _area((f.x0, f.y0, f.x1, f.y1))
        inside = max((_area((max(b[0], f.x0), max(b[1], f.y0), min(b[2], f.x1), min(b[3], f.y1)))
                      for b in upright if b[0] < f.x1 and b[2] > f.x0 and b[1] < f.y1 and b[3] > f.y0
                      and _area(b) > 2.5 * a), default=0.0)
        return inside >= 0.5 * a

    out = []
    for f in keep:
        if short(f) and (any(s.id in dropped for s in f.shapes) or in_column(f)):
            dropped |= {s.id for s in f.shapes}
        else:
            out.append(f)
    claimed.difference_update(dropped)
    return out


def _vertical_pass(eng, frame: _Frame, boxes: list[tuple], claimed: set[int], progress, p0: float, p1: float):
    found: list[Found] = []
    merged = _merge_boxes(boxes)
    for i, (px0, py0, px1, py1) in enumerate(merged):
        if progress:
            progress(p0 + (p1 - p0) * i / max(1, len(merged)))
        pad = 1.5
        region = (py0 - pad, -px1 - pad, py1 + pad, -px0 + pad)
        for text, score, box in _read(eng, frame, region, claimed):
            if (box[3] - box[1]) > 1.5 * (box[2] - box[0]):
                continue
            _accept(found, frame, text, score, box, claimed)
    return found


LONE_NUMBER = re.compile(r"[-−]?\d+(?:\.\d+)?")


def _leftover_pass(eng, frame: _Frame, found: list[Found], claimed: set[int],
                   sideways: set[int] = frozenset()) -> list[Found]:
    """Lone numbers (a "0" in a table cell) that the detector skips: read glyph-height clusters directly."""
    import numpy as np

    heights = Counter(round(f.y1 - f.y0, 1) for f in found if not f.vertical and not CJK.search(f.text))
    need = min(3, max(1, len(found) // 2))
    common = [h for h, n in heights.items() if n >= need and h >= 0.8]
    if not common:
        return []
    big = 1.3 * max(common)

    def small(sid: int) -> bool:
        b, s = frame.boxes[sid], frame.by_id[sid]
        if s.fill is None and len(s.segs) == 4 and all(isinstance(g, Line) for g in s.segs):
            return False  # a table cell
        return b[2] - b[0] <= big and b[3] - b[1] <= big

    ids = [sid for sid in frame.boxes if sid not in claimed and small(sid)]
    parent = {sid: sid for sid in ids}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    gap = 0.4
    for sid in ids:
        b = frame.boxes[sid]
        for o in frame.grid.query((b[0] - gap, b[1] - gap, b[2] + gap, b[3] + gap)):
            if o in parent and o != sid:
                ob = frame.boxes[o]
                if ob[0] <= b[2] + gap and ob[2] >= b[0] - gap and ob[1] <= b[3] + gap and ob[3] >= b[1] - gap:
                    parent[root(o)] = root(sid)
    groups: dict[int, list[int]] = defaultdict(list)
    for sid in ids:
        groups[root(sid)].append(sid)
    out: list[Found] = []
    for members in groups.values():
        bs = [frame.boxes[i] for i in members]
        x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
        x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
        h = y1 - y0
        if not any(abs(h - c) <= 0.08 * c for c in common) or not 0.3 * h <= x1 - x0 <= 4 * h:
            continue
        mset = set(members)
        near = frame.grid.query((x0 - h, y0 - h, x1 + h, y1 + h))
        if any(o not in mset and (o not in claimed or o in sideways) and small(o)
               and not frame.by_id[o].is_single_line for o in near):
            continue  # part of a line of text the detector could not read, e.g. one set vertically
        shapes = [frame.by_id[i] for i in members]
        if any(s.is_single_line and max(frame.boxes[s.id][2] - frame.boxes[s.id][0], h) > 1.05 * h
               for s in shapes):
            continue
        pad = 0.6 * h
        img = _render(shapes, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), frame.vertical)
        res, _ = eng(np.array(img.convert("RGB")), use_det=False, use_cls=False, use_rec=True)
        if not res:
            continue
        text, score = res[0][0].strip(), float(res[0][1])
        text = clean(text)
        if text in ("O", "o"):
            text = "0"
        if score < 0.9 or not LONE_NUMBER.fullmatch(text):
            continue
        claimed.update(members)
        out.append(Found(text, score, shapes, frame.vertical, x0, y0, x1, y1))
    return out


def _merge_boxes(boxes: list[tuple]) -> list[tuple]:
    out: list[list[float]] = []
    for b in sorted(boxes):
        for o in out:
            if b[0] <= o[2] + 1 and b[2] >= o[0] - 1 and b[1] <= o[3] + 1 and b[3] >= o[1] - 1:
                o[0], o[1], o[2], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])
                break
        else:
            out.append(list(b))
    return [tuple(o) for o in out]


def _frange(a: float, b: float, step: float):
    v = a
    while v < b:
        yield v
        v += step


def _signature(f: Found) -> tuple:
    keys = []
    for s in f.shapes:
        b = _frame_bbox(s, f.vertical)
        keys.append((len(s.segs), s.fill is not None,
                     round((b[0] - f.x0) / 0.1), round((b[1] - f.y0) / 0.1),
                     round((b[2] - b[0]) / 0.1), round((b[3] - b[1]) / 0.1)))
    return (round((f.y1 - f.y0) / 0.1), tuple(sorted(keys)))


def _vote(found: list[Found]) -> None:
    groups: dict[tuple, list[Found]] = defaultdict(list)
    for f in found:
        groups[_signature(f)].append(f)
    for fs in groups.values():
        if len(fs) < 2:
            continue
        tally: Counter = Counter()
        for f in fs:
            tally[f.text] += f.score
        best, weight = tally.most_common(1)[0]
        share = weight / sum(tally.values())
        for f in fs:
            if f.text != best:
                f.text = best
                f.score = max(f.score, share)
            else:
                f.score = max(f.score, min(1.0, share + 0.1 * (len(fs) - 1)))


def _is_callout(text: str) -> bool:
    """True for material notes / leaders; false for bare dimension digits and axis tags."""
    if CJK.search(text):
        return True
    if CALLOUT_MARK.search(text) and MEANINGFUL.search(text):
        return True
    return False


def _view_boxes(d: Drawing) -> list[tuple[float, float, float, float]]:
    """Crop OCR to drawing views so a callout line is not split across the sheet."""
    try:
        from .views import segment
        views = segment(d).views
        if views:
            return [v.bbox for v in views]
    except Exception:
        pass
    return []


def _callout_pass(d: Drawing, cands: list[Shape], eng,
                  progress: Callable[[float], None] | None, p0: float, p1: float) -> list[Found]:
    """Read Chinese / symbol callouts from glyph-only tiles cropped to each view.

    Renders only stroke-glyph candidates (no walls or hatch), so the detector sees
    lettering. Pure digit labels are ignored here and left to the glyph digit path.
    """
    frame = _Frame(cands, False, d.shapes, eng)
    boxes = _view_boxes(d)
    if not boxes:
        bs = frame.boxes.values()
        if not bs:
            return []
        boxes = [(min(b[0] for b in bs), min(b[1] for b in bs),
                  max(b[2] for b in bs), max(b[3] for b in bs))]
    claimed: set[int] = set()
    found: list[Found] = []
    span = TILE / PX
    step = span - OVERLAP
    # (tile, view_extent) so edge-cut checks know the view bounds.
    tiles: list[tuple[tuple[float, float, float, float], tuple[float, float, float, float]]] = []
    for vx0, vy0, vx1, vy1 in boxes:
        pad = 4.0
        extent = (vx0 - pad, vy0 - pad, vx1 + pad, vy1 + pad)
        x0, y0, x1, y1 = extent
        for y in _frange(y0, y1, step):
            for x in _frange(x0, x1, step):
                tiles.append(((x, y, min(x + span, x1), min(y + span, y1)), extent))
    cut: list[tuple] = []
    for ti, ((tx0, ty0, tx1, ty1), (X0, Y0, X1, Y1)) in enumerate(tiles):
        if progress:
            progress(p0 + (p1 - p0) * ti / max(1, len(tiles)))
        # Own claimed only: digit-path claims must not hide glyphs inside a callout line.
        for text, score, (bx0, by0, bx1, by1) in _read(eng, frame, (tx0, ty0, tx1, ty1), claimed):
            text = clean(text)
            if not _is_callout(text) or not _plausible(text, score):
                continue
            m = 1.0
            if ((bx0 < tx0 + m and tx0 > X0) or (by0 < ty0 + m and ty0 > Y0)
                    or (bx1 > tx1 - m and tx1 < X1) or (by1 > ty1 - m and ty1 < Y1)):
                cut.append((bx0, by0, bx1, by1))
                continue
            if (by1 - by0) > 1.5 * (bx1 - bx0) and len(text) > 1:
                continue  # vertical column; glyph sideways/vertical pass handles it
            _accept(found, frame, text, score, (bx0, by0, bx1, by1), claimed, split=True)
    for bx0, by0, bx1, by1 in _merge_boxes(cut):
        region = (bx0 - 3, by0 - 1.5, bx1 + 3, by1 + 1.5)
        for text, score, box in _read(eng, frame, region, claimed):
            text = clean(text)
            if not _is_callout(text) or not _plausible(text, score):
                continue
            if (box[3] - box[1]) > 1.5 * (box[2] - box[0]) and len(text) > 1:
                continue
            _accept(found, frame, text, score, box, claimed, split=True)
    return found


CALLOUT_MIN_SCORE = 0.85


def _merge_callouts(glyph: list[Found], callouts: list[Found]) -> list[Found]:
    """Pick, per group of shared strokes, whichever reading is more complete.

    A callout replaces the glyph readings it overlaps only when it covers their
    strokes and has at least as many Chinese characters; otherwise the glyph
    readings stay. Callouts over strokes nobody read must look like real text.
    """
    def cjk(f: Found) -> int:
        return len(CJK.findall(f.text))

    def ids_of(f: Found) -> set[int]:
        return {s.id for s in f.shapes}

    owner: dict[int, int] = {}
    for gi, g in enumerate(glyph):
        for sid in ids_of(g):
            owner[sid] = gi
    dropped: set[int] = set()
    taken: set[int] = set()
    extra: list[Found] = []
    for c in sorted(callouts, key=lambda f: (cjk(f), len(f.shapes), f.score), reverse=True):
        cids = ids_of(c)
        if not cids or cids & taken or c.score < CALLOUT_MIN_SCORE:
            continue
        rivals = {owner[s] for s in cids if s in owner} - dropped
        if not rivals:
            # New text: at least two Chinese characters, or a marked note like Φ8@200.
            if cjk(c) >= 2 or (CALLOUT_MARK.search(c.text) and len(c.text) >= 3 and c.score >= 0.9):
                extra.append(c)
                taken |= cids
            continue
        rival_ids = set().union(*(ids_of(glyph[i]) for i in rivals))
        contained = all(len(ids_of(glyph[i]) & cids) >= 0.8 * len(ids_of(glyph[i])) for i in rivals)
        more_complete = (cjk(c) >= sum(cjk(glyph[i]) for i in rivals)
                         and len(c.text.replace(" ", "")) >= sum(len(glyph[i].text.replace(" ", "")) for i in rivals))
        if contained and more_complete and len(cids) >= 0.9 * len(rival_ids) and len(rivals) + cjk(c) > 1:
            dropped |= rivals
            extra.append(c)
            taken |= cids | rival_ids
    return [g for i, g in enumerate(glyph) if i not in dropped] + extra


def recognize(d: Drawing, consumed: set[int], progress: Callable[[float], None] | None = None,
              page=None) -> dict:
    """Replace outlined/stroked lettering with TEXT items. Returns counts for the report.

    Digit / axis labels stay on the stroke-glyph path. Chinese and symbol callouts
    are read again from glyph-only view crops and win when they cover the same strokes
    more completely. `page` is kept for call compatibility; view crops replaced it.
    """
    _ = page
    cands = _candidates(d, consumed)
    if not cands:
        return {"text": 0, "review": 0}
    eng = _get_engine()
    claimed: set[int] = set()
    hframe = _Frame(cands, False, d.shapes, eng)
    found, upright = _horizontal_pass(eng, hframe, claimed, progress, 0.0, 0.55)
    found = _sideways_pieces(hframe, found, upright, claimed)
    found += _vertical_pass(
        eng, _Frame(cands, True, d.shapes, eng), upright, claimed, progress, 0.55, 0.75,
    )
    if found:
        # Door swings and similar loops read as "0"/"O" stand out by their size.
        mh = median(f.y1 - f.y0 for f in found)
        keep = [f for f in found
                if not (re.fullmatch(r"[0Oo]{1,2}", f.text) and f.y1 - f.y0 > 1.5 * mh)]
        kept = {id(f) for f in keep}
        for f in found:
            if id(f) not in kept:
                claimed.difference_update(s.id for s in f.shapes)
        found = keep
    sideways = {s.id for f in found if f.vertical for s in f.shapes}
    found += _leftover_pass(eng, hframe, found, claimed, sideways)
    callouts = _callout_pass(d, cands, eng, progress, 0.75, 1.0)
    found = _merge_callouts(found, callouts)
    _vote(found)
    next_id = max((t.id for t in d.texts), default=-1) + 1
    review = 0
    for f in found:
        gh = f.y1 - f.y0
        has_cjk = bool(CJK.search(f.text))
        height = gh / 1.15 if has_cjk else gh
        insert = _from_frame((f.x0, f.y0), f.vertical)
        corners = [_from_frame(q, f.vertical) for q in ((f.x0, f.y0), (f.x1, f.y1))]
        bbox = (min(c[0] for c in corners), min(c[1] for c in corners),
                max(c[0] for c in corners), max(c[1] for c in corners))
        styles = Counter((s.fill if s.fill is not None else s.style.color) for s in f.shapes)
        t = TextItem(
            text=f.text, insert=insert, height=round(height, 3), rotation=90.0 if f.vertical else 0.0,
            layer=None, color=styles.most_common(1)[0][0], font="ocr",
            bbox=bbox, width=f.x1 - f.x0, id=next_id,
        )
        t.review = f.score < REVIEW_SCORE  # type: ignore[attr-defined]
        review += t.review  # type: ignore[attr-defined]
        next_id += 1
        d.texts.append(t)
        consumed.update(s.id for s in f.shapes)
    return {"text": len(found), "review": review}


__all__ = ["available", "recognize"]
