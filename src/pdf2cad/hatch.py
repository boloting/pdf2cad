"""Rebuild HATCH entities from filled paths and families of evenly spaced parallel lines."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

from .geom import (
    Vec, angle_diff, bbox, convex_hull, distance_to_polygon, dot, line_angle, point_in_polygon,
    polygon_area, sub,
)
from .model import Arc, Drawing, Hatch, HatchFamily, Line, Seg, Shape, Style
from .spatial import Grid

ON_TOL = 0.12
TINY_FILL = 1.0
MIN_SPACING = 0.25


def _is_white(c) -> bool:
    return c is not None and all(v >= 0.98 for v in c)


def _bbox_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def fills_under_content(d: Drawing, samples: int = 40) -> bool:
    """True when PDF paints strokes/text after fills that they sit on.

    CAD plots almost always fill floors first, then draw walls on top. If we emit
    HATCH after LINE in the DXF, those fills cover the drawing. Detect the PDF
    paint order (path_id) on the largest fills before choosing draw order.
    """
    fills = [
        s for s in d.shapes
        if s.fill is not None and not _is_white(s.fill) and _bbox_area(s.bbox()) >= 100.0
    ]
    if not fills:
        return True
    fills.sort(key=lambda s: -_bbox_area(s.bbox()))
    picks = fills[:samples]
    strokes = [s for s in d.shapes if s.stroke and (s.fill is None or s.stroke)]
    grid: Grid[int] = Grid(20.0)
    for s in strokes:
        bb = s.bbox()
        if max(bb[2] - bb[0], bb[3] - bb[1]) < 1.0:
            continue
        grid.insert(bb, s.id)
    by_id = {s.id: s for s in strokes}
    under = 0
    checked = 0
    for f in picks:
        bb = f.bbox()
        pad = min(5.0, 0.05 * min(bb[2] - bb[0], bb[3] - bb[1]))
        checked += 1
        for sid in grid.query(bb, 0.0):
            s = by_id.get(sid)
            if s is None or s.path_id <= f.path_id:
                continue
            sb = s.bbox()
            mx, my = (sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2
            if bb[0] + pad <= mx <= bb[2] - pad and bb[1] + pad <= my <= bb[3] - pad:
                under += 1
                break
    if checked == 0:
        return True
    return under >= max(1, (checked + 1) // 2)


def _loop_polygon(segs: list[Seg]) -> list[Vec]:
    pts: list[Vec] = []
    for s in segs:
        fl = s.flatten()
        pts.extend(fl if not pts else fl[1:])
    if len(pts) > 1 and math.dist(pts[0], pts[-1]) < 1e-6:
        pts.pop()
    return pts


def recognize_solid(d: Drawing, consumed: set[int]) -> None:
    d.fills_under_content = fills_under_content(d)  # type: ignore[attr-defined]
    by_path: dict[int, list[Shape]] = defaultdict(list)
    for s in d.shapes:
        if s.id in consumed or s.fill is None:
            continue
        by_path[s.path_id].append(s)
    tiny: dict[tuple, Hatch] = {}
    for _pid, group in by_path.items():
        fill = group[0].fill
        if _is_white(fill):
            # White fills are masks under text or wipeouts; CAD has no use for them.
            for s in group:
                if s.stroke:
                    s.fill = None
                else:
                    consumed.add(s.id)
            continue
        b = bbox([p for s in group for p in s.points()])
        if max(b[2] - b[0], b[3] - b[1]) < TINY_FILL:
            # Dots of a stipple pattern, glyph slivers: one HATCH per area instead of thousands.
            key = (fill, group[0].style.layer, int(b[0] // 50), int(b[1] // 50))
            if key not in tiny:
                tiny[key] = Hatch(loops=[], solid=True, color=fill, layer=group[0].style.layer)
                tiny[key].tiny = True  # type: ignore[attr-defined]
                d.hatches.append(tiny[key])
            tiny[key].loops.extend(s.segs for s in group)
        else:
            d.hatches.append(Hatch(loops=[s.segs for s in group], solid=True, color=fill, layer=group[0].style.layer))
        for s in group:
            if s.stroke:
                s.fill = None
            else:
                consumed.add(s.id)


def _families(lines: list[Shape], min_lines: int) -> list[list[Shape]]:
    """Split parallel same-style lines into clusters of evenly spaced lines."""
    if len(lines) < min_lines:
        return []
    # Lines in a group differ by up to a degree; short ones are the least precise.
    ref = max(lines, key=lambda s: s.segs[0].length)  # type: ignore[union-attr]
    ang = line_angle(ref.segs[0].start(), ref.segs[0].end())
    r = math.radians(ang)
    u = (math.cos(r), math.sin(r))
    n = (-u[1], u[0])

    def off(s: Shape) -> float:
        a, b = s.segs[0].start(), s.segs[0].end()
        return dot(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), n)

    items = sorted(lines, key=off)
    offs = [off(s) for s in items]
    # Cluster by gaps in offset: a jump much larger than the local spacing splits it.
    uniq: list[float] = []
    for o in offs:
        if not uniq or o - uniq[-1] > 0.02:
            uniq.append(o)
    if len(uniq) < min_lines:
        return []
    diffs = [b - a for a, b in zip(uniq, uniq[1:])]
    out: list[list[Shape]] = []
    i = 0
    while i < len(diffs):
        s = diffs[i]
        j = i
        while j + 1 < len(diffs) and abs(diffs[j + 1] - s) <= max(0.04, 0.05 * s):
            j += 1
        count = j - i + 2
        # PDF coordinates are rounded: ANSI31 at 1:100 (0.3175) can measure 0.299.
        if count >= min_lines and median(diffs[i:j + 1]) >= MIN_SPACING:
            lo, hi = uniq[i] - 0.01, uniq[j + 1] + 0.01
            fam = [x for x in items if lo <= off(x) <= hi]
            # Short pieces that merely line up (curved symbols repeated side by side) are
            # not a hatch: real hatch lines run well past their spacing.
            if median(x.segs[0].length for x in fam) >= 1.5 * s:  # type: ignore[union-attr]
                out.extend(_split_spatial(fam, u, s))
        i = j + 1
    return [f for f in out if len({round(off(x), 2) for x in f}) >= min_lines]


def _split_spatial(fam: list[Shape], u: Vec, spacing: float) -> list[list[Shape]]:
    """Separate a family into groups whose lines overlap along the hatch direction."""
    groups: list[list[Shape]] = []
    spans: list[tuple[float, float]] = []
    for s in fam:
        a, b = dot(s.segs[0].start(), u), dot(s.segs[0].end(), u)
        lo, hi = min(a, b), max(a, b)
        for gi, (glo, ghi) in enumerate(spans):
            if lo <= ghi + spacing * 2 and hi >= glo - spacing * 2:
                groups[gi].append(s)
                spans[gi] = (min(glo, lo), max(ghi, hi))
                break
        else:
            groups.append([s])
            spans.append((lo, hi))
    return groups


def _endpoints(fam: list[Shape]) -> list[Vec]:
    pts: list[Vec] = []
    for s in fam:
        pts.append(s.segs[0].start())
        pts.append(s.segs[0].end())
    return pts


def _boundary_from_loops(pts: list[Vec], loops: list[Shape]) -> list[list[Seg]] | None:
    fb = bbox(pts)
    cands = []
    for s in loops:
        b = s.bbox()
        if b[2] < fb[0] - 1 or b[0] > fb[2] + 1 or b[3] < fb[1] - 1 or b[1] > fb[3] + 1:
            continue
        poly = _loop_polygon(s.segs)
        if len(poly) < 3:
            continue
        hits = [i for i, p in enumerate(pts) if distance_to_polygon(p, poly) <= ON_TOL]
        if hits:
            cands.append((abs(polygon_area(poly)), s, poly, set(hits)))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    for k, (_area, outer, opoly, ohits) in enumerate(cands):
        mids = [((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2) for i in range(0, len(pts), 2)]
        inside = sum(1 for m in mids if point_in_polygon(m, opoly))
        if inside < 0.8 * len(mids):
            continue
        chosen = [outer]
        covered = set(ohits)
        for _a, s, poly, hits in cands[k + 1:]:
            if all(point_in_polygon(p, opoly) or distance_to_polygon(p, opoly) <= ON_TOL for p in poly[:: max(1, len(poly) // 8)]):
                chosen.append(s)
                covered |= hits
        if len(covered) >= 0.9 * len(pts):
            return [s.segs for s in chosen]
    return None


def _boundary_from_hull(pts: list[Vec]) -> list[list[Seg]] | None:
    hull = convex_hull(pts)
    if len(hull) < 3 or abs(polygon_area(hull)) < 1e-3:
        return None
    if all(distance_to_polygon(p, hull) <= ON_TOL for p in pts):
        return [[Line(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))]]
    return None


def _boundary_from_sweep(fam: list[Shape], u: Vec) -> list[list[Seg]] | None:
    """Walk the start points up one side and the end points back down the other."""
    n = (-u[1], u[0])
    rows: dict[float, list[Shape]] = defaultdict(list)
    for s in fam:
        rows[round(dot(s.segs[0].start(), n), 2)].append(s)
    if any(len(v) > 1 for v in rows.values()):
        return None
    left, right = [], []
    for k in sorted(rows):
        g = rows[k][0].segs[0]
        a, b = g.start(), g.end()
        if dot(a, u) > dot(b, u):
            a, b = b, a
        left.append(a)
        right.append(b)
    poly = left + right[::-1]
    if abs(polygon_area(poly)) < 1e-3:
        return None
    return [[Line(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]]


def _rows(segs: list[tuple[float, float, float]], join: float) -> dict[float, list[list[float]]]:
    """(offset, t0, t1) pieces -> per offset, the covered intervals (pieces closer than join merged)."""
    rows: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for o, t0, t1 in segs:
        rows[round(o, 2)].append((min(t0, t1), max(t0, t1)))
    out: dict[float, list[list[float]]] = {}
    for o, ivs in rows.items():
        ivs.sort()
        merged = [list(ivs[0])]
        for lo, hi in ivs[1:]:
            if lo - merged[-1][1] <= join:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        out[o] = merged
    return out


def _region_from_rows(rows: dict[float, list[list[float]]], u: Vec, spacing: float, pad: float):
    """The area the hatch lines cover: each row's extent, half a spacing to either side.

    Edges along the rows sit midway between pattern lines; an edge lying on a pattern line
    makes CAD programs fill the wrong side of it.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    n = (-u[1], u[0])
    half = 0.5 * spacing
    pieces = [box(lo - pad, o - half, hi + pad, o + half) for o in rows for lo, hi in rows[o]]
    area = unary_union([p.buffer(0.01 * spacing, join_style=2) for p in pieces]).buffer(-0.01 * spacing, join_style=2)
    area = area.simplify(0.05 * spacing)

    def world(coords):
        return [(t * u[0] + o * n[0], t * u[1] + o * n[1]) for t, o in list(coords)[:-1]]

    loops: list[list[Seg]] = []
    for poly in getattr(area, "geoms", [area]):
        if poly.is_empty or poly.area < spacing * spacing:
            continue
        for ring in [poly.exterior, *poly.interiors]:
            pts = world(ring.coords)
            if len(pts) >= 3:
                loops.append([Line(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))])
    return loops or None


def _boundary_from_strips(fam: list[Shape], u: Vec, spacing: float) -> list[list[Seg]] | None:
    n = (-u[1], u[0])
    segs = [(dot(s.segs[0].start(), n), dot(s.segs[0].start(), u), dot(s.segs[0].end(), u)) for s in fam]
    return _region_from_rows(_rows(segs, 0.0), u, spacing, 0.0)


MAX_DASH = 6.0


def recognize_dashed(d: Drawing, consumed: set[int], min_rows: int = 4, min_dashes: int = 12) -> None:
    """Patterns made of short dashes on a regular lattice ("+" planting, brick, dot-dash fills).

    Each pattern line of a CAD hatch is exported as a row of equal dashes; rows repeat at a
    fixed spacing with a fixed shift along the line.  Arms of different directions that cover
    the same area (the two strokes of a "+") end up in one HATCH.
    """
    short = [
        s for s in d.shapes
        if s.id not in consumed and s.stroke and s.is_single_line and not s.style.dashes
        and s.segs[0].length <= MAX_DASH  # type: ignore[union-attr]
    ]
    groups: dict[tuple, list[Shape]] = defaultdict(list)
    for s in short:
        a = line_angle(s.segs[0].start(), s.segs[0].end())
        groups[(s.style, round(a * 2) / 2 % 180, round(s.segs[0].length, 1))].append(s)  # type: ignore[union-attr]
    found = []
    for (style, ang, _ln), group in groups.items():
        if len(group) < min_dashes:
            continue
        r = math.radians(ang)
        u = (math.cos(r), math.sin(r))
        n = (-u[1], u[0])
        info = {}
        for s in group:
            t0, t1 = dot(s.segs[0].start(), u), dot(s.segs[0].end(), u)
            info[s.id] = (dot(s.segs[0].start(), n), min(t0, t1), max(t0, t1))
        for comp in _dash_components(group, info):
            # Neighbouring areas may be hatched with different origins: peel off one lattice at a time.
            for _ in range(4):
                res = _dash_family(comp, info, ang, u, n, min_rows, min_dashes)
                if not res:
                    break
                fam_def, region, fitted = res
                found.append((style, fam_def, region, fitted))
                ids = {s.id for s in fitted}
                comp = [s for s in comp if s.id not in ids]
    # Arms of one symbol: same style, overlapping areas.
    used = [False] * len(found)
    for i, (style, fam_i, region_i, shapes_i) in enumerate(found):
        if used[i]:
            continue
        fams, region, shapes = [fam_i], region_i, list(shapes_i)
        for j in range(i + 1, len(found)):
            st, fj, rj, sj = found[j]
            if used[j] or st != style:
                continue
            inter = region.intersection(rj).area
            if inter >= 0.6 * min(region.area, rj.area):
                fams.append(fj)
                region = region.union(rj)
                shapes += sj
                used[j] = True
        loops = _loops_from_area(region.simplify(0.05 * fam_i.spacing))
        if not loops:
            continue
        h = Hatch(loops=loops, solid=False, color=style.color, layer=style.layer, families=fams, name="USER")
        h.line_width = style.width  # type: ignore[attr-defined]
        d.hatches.append(h)
        consumed.update(s.id for s in shapes)


def _loops_from_area(area) -> list[list[Seg]]:
    loops: list[list[Seg]] = []
    for poly in getattr(area, "geoms", [area]):
        if poly.is_empty or not hasattr(poly, "exterior"):
            continue
        for ring in [poly.exterior, *poly.interiors]:
            pts = list(ring.coords)[:-1]
            if len(pts) >= 3:
                loops.append([Line(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))])
    return loops


def _dash_components(group: list[Shape], info: dict) -> list[list[Shape]]:
    """Split dashes into areas: neighbours lie within a few dash lengths of each other."""
    ln = median(info[s.id][2] - info[s.id][1] for s in group)
    return _components(group, max(3.0 * ln, 1.0))


def _components(group: list[Shape], reach: float) -> list[list[Shape]]:
    from .spatial import Grid

    grid: Grid[int] = Grid(reach)
    for i, s in enumerate(group):
        grid.insert(s.bbox(), i)
    parent = list(range(len(group)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, s in enumerate(group):
        for j in grid.query(s.bbox(), reach):
            if j > i:
                parent[root(j)] = root(i)
    comps: dict[int, list[Shape]] = defaultdict(list)
    for i, s in enumerate(group):
        comps[root(i)].append(s)
    return list(comps.values())


def _dash_family(fam: list[Shape], info: dict, ang: float, u: Vec, n: Vec, min_rows: int, min_dashes: int):
    if len(fam) < min_dashes:
        return None
    rows: dict[float, list[float]] = defaultdict(list)
    for s in fam:
        o, t0, _t1 = info[s.id]
        rows[round(o, 2)].append(t0)
    if len(rows) < min_rows:
        return None
    offs = sorted(rows)
    steps = [b - a for a, b in zip(offs, offs[1:])]
    spacing = median(steps)
    if spacing < 0.3:
        return None
    gaps = sorted(b - a for o in offs for a, b in zip(sorted(rows[o]), sorted(rows[o])[1:]) if b - a > 0.05)
    if len(gaps) < min_dashes // 2:
        return None
    period = gaps[len(gaps) // 4]
    ln = median(info[s.id][2] - info[s.id][1] for s in fam)
    if period <= ln * 1.05:
        return None
    # Every dash start must fall on the lattice: t = t00 + k * shift + m * period on row k.
    o0, t00 = offs[0], min(rows[offs[0]])
    shifts = []
    for a, b in zip(offs, offs[1:]):
        if abs((b - a) - spacing) < 0.05 * spacing:
            shifts.append((min(rows[b]) - min(rows[a])) % period)
    if not shifts:
        return None
    shift = sorted(shifts)[len(shifts) // 2]
    # Small errors add up over a hundred rows: refine from the far ends, snap to round fractions.
    k_far = round((offs[-1] - o0) / spacing)
    if k_far > 0:
        spacing = (offs[-1] - o0) / k_far
    spans = []
    for o in offs:
        ts = sorted(rows[o])
        m = round((ts[-1] - ts[0]) / period)
        if m >= 3:
            spans.append((ts[-1] - ts[0]) / m)
    if spans:
        period = median(spans)
    for frac in (0, 1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1):
        if abs(shift - frac * period) <= 0.03 * period:
            shift = frac * period % period
            break
    fitted = []
    for s in fam:
        o, t, _t1 = info[s.id]
        k = round((o - o0) / spacing)
        if abs((o - o0) - k * spacing) > 0.05 * spacing:
            continue
        e = (t - t00 - k * shift) % period
        if min(e, period - e) <= max(0.05, 0.02 * period):
            fitted.append(s)
    if len(fitted) < max(min_dashes, 0.3 * len(fam)):
        return None
    if len({round(info[s.id][0], 2) for s in fitted}) < min_rows:
        return None
    if shift > period / 2:
        shift -= period
    base = (t00 * u[0] + o0 * n[0], t00 * u[1] + o0 * n[1])
    segs = [info[s.id] for s in fitted]
    loops = _region_from_rows(_rows(segs, period - ln + 0.05 * period), u, spacing, 0.5 * (period - ln))
    if not loops:
        return None
    region = _rebuild(loops)
    return HatchFamily(ang, base, spacing, shift, (ln, -(period - ln))), region, fitted


def _rebuild(loops: list[list[Seg]]):
    """Loops back to one shapely area (outer rings minus the rings inside them)."""
    from shapely.geometry import Polygon

    polys = [Polygon(pts).buffer(0) for pts in (_loop_polygon(lp) for lp in loops) if len(pts) >= 3]
    polys.sort(key=lambda p: -p.area)
    area = Polygon()
    for p in polys:
        if area.is_empty:
            area = p
        elif area.contains(p.representative_point()) and area.contains(p):
            area = area.symmetric_difference(p)
        else:
            area = area.union(p)
    return area


def _pattern_hatch(fam: list[Shape], style: Style, loops: list[Shape]) -> Hatch | None:
    ref = max(fam, key=lambda s: s.segs[0].length)  # type: ignore[union-attr]
    pts = _endpoints(fam)
    r = math.radians(line_angle(ref.segs[0].start(), ref.segs[0].end()))
    u = (math.cos(r), math.sin(r))
    n = (-u[1], u[0])
    mids = [((s.segs[0].start()[0] + s.segs[0].end()[0]) / 2, (s.segs[0].start()[1] + s.segs[0].end()[1]) / 2) for s in fam]
    offs = sorted({round(dot(m, n), 4) for m in mids})
    diffs = sorted(b - a for a, b in zip(offs, offs[1:]) if b - a > 0.02)
    spacing = diffs[len(diffs) // 2]
    strips = _boundary_from_strips(fam, u, spacing)
    boundary = _boundary_from_loops(pts, loops) or _boundary_from_hull(pts) or _boundary_from_sweep(fam, u)
    if boundary is not None and strips is not None:
        # A drawn outline that also takes in unhatched ground is the wrong one.
        extra = _rebuild(boundary).difference(_rebuild(strips).buffer(spacing))
        if extra.area > 0.03 * _rebuild(strips).area + 4 * spacing * spacing:
            boundary = None
    boundary = boundary or strips
    if boundary is None:
        return None
    h = Hatch(
        loops=boundary, solid=False, color=style.color, layer=style.layer,
        families=[HatchFamily(math.degrees(r) % 180, ref.segs[0].start(), spacing)],
    )
    h.line_width = style.width  # type: ignore[attr-defined]
    return h


def recognize_pattern(d: Drawing, consumed: set[int], min_lines: int = 4) -> None:
    lines = [
        s for s in d.shapes
        if s.id not in consumed and s.stroke and s.is_single_line and not s.style.dashes
    ]
    # CAD exporters usually write one hatch as one path; lines from such a path are
    # grouped on their own so stray parallel lines elsewhere cannot join them.
    per_path: dict[int, int] = defaultdict(int)
    for s in lines:
        per_path[s.path_id] += 1
    by_src: dict[tuple, list[tuple[float, Shape]]] = defaultdict(list)
    for s in lines:
        a = line_angle(s.segs[0].start(), s.segs[0].end()) % 180
        pid = s.path_id if per_path[s.path_id] >= min_lines else -1
        by_src[(s.style, pid)].append((a, s))
    loops = [
        s for s in d.shapes
        if s.id not in consumed and s.closed and (len(s.segs) > 1 or s.is_circle)
    ]

    found: list[tuple[Hatch, list[Shape], list[Seg] | None]] = []
    used: set[int] = set()
    # Exact half-degree bins first; then what is left, with the scatter of short lines
    # whose rounded coordinates tilt them by up to a degree.
    def take(parts, style, scattered=False):
        for part in parts:
            for fam in _families(part, min_lines):
                if scattered and len({round(line_angle(s.segs[0].start(), s.segs[0].end()) % 180 * 2) % 360 for s in fam}) < 2:
                    # Parallel to the half degree: the first pass judged these already.
                    continue
                h = _pattern_hatch(fam, style, loops)
                if h is not None:
                    found.append((h, fam, h.loops[0]))
                    used.update(s.id for s in fam)

    for (style, pid), items in by_src.items():
        for group in _angle_bins(items):
            # Lines from separate paths: keep areas apart so their spacings do not interleave.
            take([group] if pid != -1 else _components(group, 5.0), style)
    for (style, _pid), items in by_src.items():
        left = [(a, s) for a, s in items if s.id not in used]
        if len(left) < min_lines:
            continue
        angle = {s.id: a for a, s in left}
        for area in _components([s for _a, s in left], 5.0):
            if len(area) >= min_lines:
                take(_angle_chains([(angle[s.id], s) for s in area]), style, scattered=True)

    # Cross hatching: two families with the same boundary become one pattern.
    merged: list[tuple[Hatch, list[Shape]]] = []
    for h, fam, outer in found:
        for mh, mfam in merged:
            if mh.layer == h.layer and mh.color == h.color and _same_loop(mh.loops[0], h.loops[0]):
                mh.families.extend(h.families)
                mfam.extend(fam)
                break
        else:
            merged.append((h, list(fam)))

    for h, fam in merged:
        _name_pattern(h)
        d.hatches.append(h)
        consumed.update(s.id for s in fam)


ANGLE_TOL = 1.0


def _angle_bins(items: list[tuple[float, Shape]]) -> list[list[Shape]]:
    out: dict[float, list[Shape]] = defaultdict(list)
    for a, s in items:
        out[round(a * 2) / 2 % 180].append(s)
    return list(out.values())


def _angle_chains(items: list[tuple[float, Shape]]) -> list[list[Shape]]:
    """Lines of one small area whose directions step by less than ANGLE_TOL, 0° next to 180°.

    Short hatch lines with rounded PDF coordinates scatter by about a degree around the
    pattern angle, so half-degree bins split them.
    """
    items = sorted(items, key=lambda x: x[0])
    chains: list[list[tuple[float, Shape]]] = []
    for a, s in items:
        if chains and a - chains[-1][-1][0] <= ANGLE_TOL:
            chains[-1].append((a, s))
        else:
            chains.append([(a, s)])
    if len(chains) > 1 and chains[0][0][0] + 180 - chains[-1][-1][0] <= ANGLE_TOL:
        chains[0] = chains.pop() + chains[0]
    return [[s for _a, s in c] for c in chains]


def _same_loop(a: list[Seg], b: list[Seg]) -> bool:
    pa, pb = _loop_polygon(a), _loop_polygon(b)
    ba, bb = bbox(pa), bbox(pb)
    return all(abs(x - y) < 0.2 for x, y in zip(ba, bb))


GAP = 0.3  # paper mm: drawn edges that stop this short of meeting still close a region
COVER = 0.6  # share of a region the fill must cover to take the whole region


def _edge_lines(d: Drawing, consumed: set[int]):
    """Stroked geometry left after hatch recognition, as shapely lines with an index."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree

    lines = []
    for s in d.shapes:
        if s.id in consumed or not s.stroke:
            continue
        pts: list[Vec] = []
        for g in s.segs:
            fl = g.flatten()
            pts.extend(fl if not pts else fl[1:])
        if s.closed and pts and math.dist(pts[0], pts[-1]) > 1e-6:
            pts.append(pts[0])
        if len(pts) >= 2:
            ln = LineString(pts)
            if ln.length > 1e-6:
                lines.append(ln)
    return lines, STRtree(lines)


def _extend(line, by: float):
    """Lengthen both open ends so edges that nearly meet cross and close a region."""
    from shapely.geometry import LineString

    c = list(line.coords)
    if len(c) < 2 or c[0] == c[-1]:
        return line

    def push(p, q):
        dd = math.dist(p, q)
        if dd < 1e-9:
            return p
        return (p[0] + (p[0] - q[0]) / dd * by, p[1] + (p[1] - q[1]) / dd * by)

    c[0] = push(c[0], c[1])
    c[-1] = push(c[-1], c[-2])
    return LineString(c)


def _faces(seed, lines, tree, slack: float, angles: tuple[float, ...] = ()):
    from shapely.geometry import box
    from shapely.ops import polygonize, unary_union

    x0, y0, x1, y1 = seed.bounds
    m = GAP + 2 * slack + 0.1 * max(x1 - x0, y1 - y0)
    near = [lines[i] for i in tree.query(box(x0 - m, y0 - m, x1 + m, y1 + m))]
    if angles:
        # Stray pieces of the pattern itself (corner stubs left out of the family).
        inner = seed.buffer(slack)
        near = [ln for ln in near if not (_parallel(ln, angles) and inner.contains(ln))]
    if not near:
        return []
    noded = unary_union([_extend(ln, GAP) for ln in near])
    return list(polygonize(noded))


def _parallel(ln, angles: tuple[float, ...]) -> bool:
    c = list(ln.coords)
    if len(c) != 2:
        return False
    a = line_angle(c[0], c[1])
    return any(angle_diff(a, b) <= 2 * ANGLE_TOL for b in angles)


def _snap_region(seed, lines, tree, slack: float, angles: tuple[float, ...] = ()):
    """The union of drawn regions the fill covers, plus any fill no drawn region explains.

    `slack` is how far the fill's own outline may stray from the true edge (pattern
    spacing for line hatches); thinner leftovers along a chosen region are dropped.
    None when the drawn edges do not explain the fill.
    """
    from shapely.errors import GEOSException
    from shapely.validation import make_valid

    try:
        return _snap(make_valid(seed), lines, tree, slack, angles)
    except GEOSException:
        return None


def _snap(seed, lines, tree, slack: float, angles: tuple[float, ...]):
    from shapely.ops import unary_union

    picked = []
    # Symbols drawn inside the fill (aggregate marks, column crosses) close small regions
    # of their own; they say nothing about the fill's edge.
    least = 4 * slack * slack
    for f in _faces(seed, lines, tree, slack, angles):
        if f.area <= least or not f.is_valid:
            continue
        if f.intersection(seed).area >= COVER * f.area:
            picked.append(f)
    if not picked:
        return None
    region = unary_union(picked)
    if region.intersection(seed).area < 0.5 * seed.area:
        return None
    r = max(slack, GAP)
    rest = seed.difference(region)
    rest = rest.buffer(-r, join_style=2).buffer(r, join_style=2).intersection(seed).difference(region)
    keep = [p for p in getattr(rest, "geoms", [rest]) if p.area > r * r * 4]
    if keep:
        region = unary_union([region, *keep])
    # Regions that share an edge differ in the last digits; close the hairline between them.
    return region.buffer(0.005, join_style=2).buffer(-0.005, join_style=2)


def fit_regions(d: Drawing, consumed: set[int]) -> None:
    """One hatch per drawn region: rebuild hatch outlines from the lines that enclose them.

    CAD hatches fill areas bounded by walls, kerbs and other drawn edges. A PDF only keeps
    the fill (split into pieces for solids, clipped pattern lines otherwise), so the area
    is looked up again among the closed regions the drawn edges form.
    """
    from shapely.ops import unary_union

    lines, tree = _edge_lines(d, consumed)
    out: list[Hatch] = []
    solids: dict[tuple, list] = defaultdict(list)
    dots: dict[tuple, list[Hatch]] = defaultdict(list)
    for h in d.hatches:
        if h.solid and getattr(h, "tiny", False):
            dots[(h.color, h.layer)].append(h)
            continue
        if h.solid:
            area = _rebuild(h.loops)
            if not area.is_empty:
                solids[(h.color, h.layer)].append((h, area))
            else:
                out.append(h)
            continue
        seed = _rebuild(h.loops)
        if seed.is_empty:
            out.append(h)
            continue
        slack = max(f.spacing for f in h.families) if h.families else GAP
        seed = _fill_holes(seed, 16 * slack * slack)
        angles = tuple(f.angle for f in h.families)
        region = _snap_region(seed, lines, tree, slack, angles) if lines else None
        out.extend(_split(h, region) if region is not None else [h])
    for (_color, _layer), items in solids.items():
        base = items[0][0]
        for group in _fill_pieces(items, lines, tree):
            part = unary_union([a.buffer(0.02, join_style=2) for a in group]).buffer(-0.02, join_style=2)
            for piece in getattr(part, "geoms", [part]):
                if piece.is_empty:
                    continue
                h = Hatch(loops=[], solid=True, color=base.color, layer=base.layer)
                region = _snap_region(piece, lines, tree, GAP) if lines else None
                out.extend(_split(h, region if region is not None else piece))
    for (color, layer), tiny in dots.items():
        patterns, used = _dot_hatches([lp for h in tiny for lp in h.loops], color, layer, lines, tree)
        out.extend(patterns)
        for h in tiny:
            h.loops = [lp for lp in h.loops if id(lp) not in used]
            if h.loops:
                out.append(h)
    d.hatches = out


MIN_DOTS = 12


def _dot_hatches(loops: list[list[Seg]], color, layer, lines, tree) -> tuple[list[Hatch], set[int]]:
    """Dots on a lattice (DOTS) become one pattern per area; returns those and the ids
    of the dot loops they replace. Dots that do not line up stay small solid fills.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    pts = []
    for lp in loops:
        poly = _loop_polygon(lp)
        if len(poly) < 3:
            continue
        b = bbox(poly)
        pts.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, lp))
    if len(pts) < MIN_DOTS:
        return [], set()
    grid: Grid[int] = Grid(2.0)
    for i, (x, y, _lp) in enumerate(pts):
        grid.insert((x, y, x, y), i)
    nn = []
    for i, (x, y, _lp) in enumerate(pts):
        ds = [math.dist((x, y), pts[j][:2]) for j in grid.query((x, y, x, y), 2.0) if j != i]
        ds = [v for v in ds if v > 1e-3]
        if ds:
            nn.append(min(ds))
    if not nn:
        return [], set()
    step = median(nn)
    out: list[Hatch] = []
    used: set[int] = set()
    for comp in _point_components(pts, 1.6 * step):
        fam = _dot_lattice(comp) if len(comp) >= MIN_DOTS else None
        if fam is None:
            continue
        used.update(id(p[2]) for p in comp)
        hx, hy = -fam.dashes[1] * 0.55, fam.spacing * 0.55
        seed = unary_union([box(x - hx, y - hy, x + hx, y + hy) for x, y, _ in comp])
        region = _snap_region(seed, lines, tree, max(hx, hy) * 2) if lines else None
        h = Hatch(loops=[], solid=False, color=color, layer=layer, families=[fam], name="USER")
        h.line_width = 0.0  # type: ignore[attr-defined]
        _name_pattern(h)
        out.extend(_split(h, region if region is not None else seed))
    return out, used


def _point_components(pts: list, reach: float) -> list[list]:
    grid: Grid[int] = Grid(reach)
    for i, (x, y, _lp) in enumerate(pts):
        grid.insert((x, y, x, y), i)
    parent = list(range(len(pts)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, (x, y, _lp) in enumerate(pts):
        for j in grid.query((x, y, x, y), reach):
            if j > i and math.dist((x, y), pts[j][:2]) <= reach:
                parent[root(j)] = root(i)
    comps: dict[int, list] = defaultdict(list)
    for i, p in enumerate(pts):
        comps[root(i)].append(p)
    return list(comps.values())


def _dot_lattice(comp: list) -> HatchFamily | None:
    """Horizontal rows of evenly spaced dots, each row shifted by the same amount."""
    rows: list[list] = []
    for p in sorted(comp, key=lambda p: p[1]):
        if rows and abs(p[1] - rows[-1][0][1]) <= 0.05:
            rows[-1].append(p)
        else:
            rows.append([p])
    rows = [sorted(r, key=lambda p: p[0]) for r in rows if len(r) >= 2]
    if len(rows) < 3:
        return None
    gaps = [b[0] - a[0] for r in rows for a, b in zip(r, r[1:])]
    period = median(gaps)
    if period < 0.2 or sum(1 for g in gaps if abs(g - period) <= 0.1 * period) < 0.7 * len(gaps):
        return None
    ry = [median(p[1] for p in r) for r in rows]
    steps = [b - a for a, b in zip(ry, ry[1:])]
    spacing = median(steps)
    if spacing < 0.2 or sum(1 for s in steps if abs(s - spacing) <= 0.1 * spacing) < 0.7 * len(steps):
        return None
    x0, y0 = rows[0][0][0], ry[0]
    shifts = []
    for a, b, ya, yb in zip(rows, rows[1:], ry, ry[1:]):
        if abs((yb - ya) - spacing) <= 0.1 * spacing:
            shifts.append((b[0][0] - a[0][0]) % period)
    shift = median(shifts) if shifts else 0.0
    # The error of a measured shift adds up row after row; CAD lattices use round fractions.
    for frac in (0, 1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1):
        if abs(shift - frac * period) <= 0.05 * period:
            shift = frac * period % period
            break
    on = 0
    for x, y, _lp in comp:
        k = round((y - y0) / spacing)
        e = (x - x0 - k * shift) % period
        if abs(y - y0 - k * spacing) <= 0.1 * spacing and min(e, period - e) <= 0.1 * period:
            on += 1
    # Stipple (sand, concrete) is random; only a true lattice is a DOTS pattern.
    if on < 0.85 * len(comp):
        return None
    return HatchFamily(0.0, (x0, y0), spacing, shift, (0.0, -period))


def _fill_holes(area, max_hole: float):
    """Close gaps a few pattern spacings across (breaks in dashed pattern lines)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = []
    for p in getattr(area, "geoms", [area]):
        if not hasattr(p, "exterior"):
            continue
        holes = [r for r in p.interiors if Polygon(r).area > max_hole]
        polys.append(Polygon(p.exterior, holes))
    return unary_union(polys) if polys else area


def _fill_pieces(items, lines, tree) -> list[list]:
    """Group same-colour fills that are pieces of one area.

    PDF writers cut a filled area into triangles or strips; the cuts are not drawn. Two
    fills that meet along a drawn line (a column against a wall) stay apart.
    """
    from shapely.strtree import STRtree

    areas = [a for _h, a in items]
    parent = list(range(len(areas)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    at = STRtree(areas)
    for i, a in enumerate(areas):
        for j in at.query(a.buffer(0.02)):
            j = int(j)
            if j <= i or root(i) == root(j):
                continue
            b = areas[j]
            if a.intersection(b).area > 0.05 * min(a.area, b.area):
                parent[root(j)] = root(i)
                continue
            shared = a.boundary.intersection(b.buffer(0.02))
            if shared.length < 0.05:
                continue
            drawn = [lines[k] for k in tree.query(shared.buffer(0.05))]
            loose = shared.difference(_buffered(drawn, 0.05)) if drawn else shared
            if loose.length > 0.5 * shared.length:
                parent[root(j)] = root(i)
    groups: dict[int, list] = defaultdict(list)
    for i, a in enumerate(areas):
        groups[root(i)].append(a)
    return list(groups.values())


def _buffered(geoms, r: float):
    from shapely.ops import unary_union

    return unary_union([g.buffer(r) for g in geoms])


def _split(h: Hatch, region) -> list[Hatch]:
    """One HATCH per separate area."""
    import copy

    res = []
    for poly in getattr(region, "geoms", [region]):
        if poly.is_empty or not hasattr(poly, "exterior"):
            continue
        loops = _loops_from_area(poly.simplify(0.01))
        if not loops:
            continue
        n = copy.copy(h)
        n.loops = loops
        n.families = list(h.families)
        res.append(n)
    return res


ANSI_SPACING = 3.175
DOTS_SPACING = 1.5875


def _name_pattern(h: Hatch) -> None:
    """Name the pattern after the AutoCAD predefined one it reproduces, when it does.

    The HATCH keeps its exact pattern lines either way; the name, scale and angle let CAD
    users edit it as the standard pattern (ANSI31 at 20, rotated 90°, ...).
    """
    fams = h.families
    h.name = "USER"
    if len(fams) == 1 and not fams[0].dashes:
        h.name, h.pattern_scale = "ANSI31", fams[0].spacing / ANSI_SPACING
        h.pattern_angle = (fams[0].angle - 45) % 360
    elif (
        len(fams) == 2 and not fams[0].dashes and not fams[1].dashes
        and abs(fams[0].spacing - fams[1].spacing) < 0.02
        and abs(angle_diff(fams[0].angle, fams[1].angle) - 90) < 0.5
    ):
        h.name, h.pattern_scale = "ANSI37", fams[0].spacing / ANSI_SPACING
        h.pattern_angle = (min(f.angle for f in fams) - 45) % 90
    elif len(fams) == 1 and len(fams[0].dashes) == 2 and abs(fams[0].dashes[0]) < 1e-6:
        period = -fams[0].dashes[1]
        if abs(period - fams[0].spacing) <= 0.1 * fams[0].spacing:
            h.name, h.pattern_scale = "DOTS", fams[0].spacing / DOTS_SPACING
            h.pattern_angle = fams[0].angle % 360
    h.pattern_scale = round(h.pattern_scale, 4)


__all__ = ["fills_under_content", "recognize_dashed", "recognize_pattern", "recognize_solid", "Arc"]
