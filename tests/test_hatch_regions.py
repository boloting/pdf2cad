import math

import pytest

from pdf2cad import hatch
from pdf2cad.convert import strips_to_lines
from pdf2cad.model import Drawing, Hatch, HatchFamily, Line, Shape, Style

INK = Style(None, (0, 0, 0), 0.25)
THIN = Style(None, (0, 0, 0), 0.1)
GREY = (0.6, 0.6, 0.6)


class _Ids:
    n = 0

    def __call__(self) -> int:
        self.n += 1
        return self.n


def _d() -> tuple[Drawing, _Ids]:
    return Drawing(width=200, height=200), _Ids()


def _line(d, ids, a, b, style=INK):
    d.shapes.append(Shape([Line(a, b)], False, style, id=ids(), path_id=ids()))


def _fill(d, ids, pts, color=GREY):
    segs = [Line(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    d.shapes.append(Shape(segs, True, Style(None, color, 0.0), stroke=False, fill=color, id=ids(), path_id=ids()))


def _box(d, ids, x0, y0, x1, y1, gap=0.0):
    """Four separate edge lines; `gap` leaves the corners open by that much."""
    _line(d, ids, (x0 + gap, y0), (x1, y0))
    _line(d, ids, (x1, y0 + gap), (x1, y1))
    _line(d, ids, (x1 - gap, y1), (x0, y1))
    _line(d, ids, (x0, y1 - gap), (x0, y0))


def _corners(h: Hatch) -> list:
    return [tuple(round(v, 2) for v in p) for p in hatch._loop_polygon(h.loops[0])]


def _diagonals(d, ids, x0, y0, x1, y1, spacing, jitter=0.0):
    """45° hatch lines clipped to a box, as a CAD plot writes them (one path each)."""
    from shapely.geometry import LineString, box

    area = box(x0, y0, x1, y1)
    k = 0
    c = x0 - (y1 - y0)
    while c < x1:
        ln = LineString([(c, y0), (c + 2 * (y1 - y0) + 2 * (x1 - x0), y0 + 2 * (y1 - y0) + 2 * (x1 - x0))])
        seg = ln.intersection(area)
        if not seg.is_empty and seg.length > 1e-6:
            (ax, ay), (bx, by) = list(seg.coords)[0], list(seg.coords)[-1]
            j = jitter if k % 2 else -jitter
            _line(d, ids, (ax, ay + j), (bx, by), THIN)
        c += spacing * math.sqrt(2)
        k += 1


def _regions(d, consumed=None):
    consumed = set() if consumed is None else consumed
    hatch.recognize_solid(d, consumed)
    hatch.recognize_pattern(d, consumed)
    hatch.fit_regions(d, consumed)
    return consumed


def test_pattern_takes_the_drawn_region_even_with_open_corners():
    d, ids = _d()
    _box(d, ids, 10, 10, 30, 20, gap=0.2)
    _diagonals(d, ids, 10.4, 10.3, 29.7, 19.8, 1.0)
    _regions(d)
    pats = [h for h in d.hatches if not h.solid]
    assert len(pats) == 1
    assert pats[0].name == "ANSI31"
    xs = sorted({p[0] for p in _corners(pats[0])})
    ys = sorted({p[1] for p in _corners(pats[0])})
    assert len(_corners(pats[0])) == 4
    assert xs[0] == pytest.approx(10, abs=0.05) and xs[-1] == pytest.approx(30, abs=0.05)
    assert ys[0] == pytest.approx(10, abs=0.05) and ys[-1] == pytest.approx(20, abs=0.05)


def test_fill_cut_into_triangles_becomes_one_hatch():
    d, ids = _d()
    _box(d, ids, 50, 50, 60, 55)
    _fill(d, ids, [(50, 50), (60, 50), (60, 55)])
    _fill(d, ids, [(50, 50), (60, 55), (50, 55)])
    _regions(d)
    solids = [h for h in d.hatches if h.solid]
    assert len(solids) == 1
    assert len(_corners(solids[0])) == 4


def test_fills_split_by_a_drawn_line_stay_apart():
    d, ids = _d()
    _box(d, ids, 50, 50, 55, 55)
    _box(d, ids, 55, 50, 57, 80)
    _fill(d, ids, [(50, 50), (55, 50), (55, 55), (50, 55)])
    _fill(d, ids, [(55, 50), (57, 50), (57, 80), (55, 80)])
    _regions(d)
    assert len([h for h in d.hatches if h.solid]) == 2


def test_dot_lattice_becomes_dots_pattern():
    d, ids = _d()
    _box(d, ids, 100, 100, 110, 108)
    for r in range(8):
        for c in range(10):
            x, y = 100.5 + c * 1.0 + (0.5 if r % 2 else 0), 100.5 + r * 1.0
            if x < 109.8:
                _fill(d, ids, [(x - 0.05, y - 0.05), (x + 0.05, y - 0.05), (x + 0.05, y + 0.05), (x - 0.05, y + 0.05)], (0, 0, 0))
    _regions(d)
    pats = [h for h in d.hatches if not h.solid]
    assert [h.name for h in pats] == ["DOTS"]
    assert pats[0].families[0].dashes == (0.0, pytest.approx(-1.0, abs=0.01))
    assert len(_corners(pats[0])) == 4
    assert not [h for h in d.hatches if h.solid]


def test_rounded_hatch_lines_of_a_small_section_are_found():
    """Seven lines 0.3 apart whose directions scatter by about a degree (rounded PDF coordinates)."""
    d, ids = _d()
    _box(d, ids, 20, 120, 21, 123)
    _diagonals(d, ids, 20, 120, 21, 123, 0.3, jitter=0.012)
    _regions(d)
    pats = [h for h in d.hatches if not h.solid]
    assert len(pats) == 1 and pats[0].name == "ANSI31"


def test_short_heavy_bar_becomes_a_line_but_thin_partition_stays_a_fill():
    d, ids = _d()
    _fill(d, ids, [(10, 150), (12.1, 150), (12.1, 150.22), (10, 150.22)], (0, 0, 0))
    _line(d, ids, (40, 150), (42.1, 150))
    _line(d, ids, (40, 150.22), (42.1, 150.22))
    _fill(d, ids, [(40, 150), (42.1, 150), (42.1, 150.22), (40, 150.22)], (0, 0, 0))
    assert strips_to_lines(d, set()) == 1
    bar = [s for s in d.shapes if s.is_single_line and s.style.width == pytest.approx(0.22)]
    assert len(bar) == 1 and bar[0].bbox()[0] == pytest.approx(10)


@pytest.mark.parametrize("angle, name, rot", [
    (45, "ANSI31", 0), (135, "ANSI31", 90), (0, "ANSI31", 315), (90, "ANSI31", 45),
])
def test_single_line_families_are_named_ansi31(angle, name, rot):
    h = Hatch(loops=[], solid=False, color=None, layer=None, families=[HatchFamily(angle, (0, 0), 0.635)])
    hatch._name_pattern(h)
    assert h.name == name
    assert h.pattern_angle == pytest.approx(rot)
    assert h.pattern_scale == pytest.approx(0.2)
