"""Discipline, sheet type, page kind and per-view checks. No fixture is named after a real file."""

import io

import ezdxf
import pymupdf
import pytest

from drawings import Page
from pdf2cad import measure
from pdf2cad.cli import main
from pdf2cad.convert import Options, convert_bytes, _separate_maps, _view_title
from pdf2cad.discipline import classify_strings, policy_for
from pdf2cad.layers import roles_in
from pdf2cad.model import Drawing, Line, Shape, Style
from pdf2cad.pagecheck import classify_page
from pdf2cad.views import segment
from test_rectify import SHRINK, _hdim, conflict_plan_pdf

MM = 72 / 25.4


def _pdf_page():
    doc = pymupdf.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    return doc, page


def _reload(result):
    return ezdxf.read(io.StringIO(result.dxf_bytes().decode("utf-8")))


def _wall(a, b, width=0.4):
    return Shape([Line(a, b)], False, Style(None, (0, 0, 0), width), True, None)


def _rect(x0, y0, x1, y1, width=0.4):
    return [
        _wall((x0, y0), (x1, y0), width),
        _wall((x1, y0), (x1, y1), width),
        _wall((x1, y1), (x0, y1), width),
        _wall((x0, y1), (x0, y0), width),
        _wall((x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2), width),
    ]


def _with_title(pdf: bytes, lines: list[str]) -> bytes:
    doc = pymupdf.open(stream=pdf)
    page = doc[0]
    for i, text in enumerate(lines):
        page.insert_text(pymupdf.Point(36, 18 + i * 14), text, fontsize=11, fontname="china-s")
    return doc.tobytes()


def _gap(doc):
    xs = sorted({
        round(e.dxf.start.x, 3) for e in doc.modelspace().query("LINE")
        if abs(e.dxf.start.x - e.dxf.end.x) < 1e-6 and abs(e.dxf.start.y - e.dxf.end.y) > 2000
        and roles_in(doc).get(e.dxf.layer) not in ("views", "source")
    })
    return xs


@pytest.mark.parametrize(
    ("lines", "discipline", "sheet"),
    [
        (["图号 建施-03", "一层平面图 1:100"], "建筑", "平面图"),
        (["图号 结施-12", "基础平面图"], "结构", "平面图"),
        (["图号 水施-02", "给排水平面图"], "给排水", "平面图"),
        (["图号 暖施-01", "空调平面图"], "暖通", "平面图"),
        (["图号 电施-04", "照明平面图"], "电气", "平面图"),
        (["图号 总施-01", "总平面图"], "总图", "总平面"),
        (["JS-15", "二层平面图"], "建筑", "平面图"),
        (["GS-02", "KL1 配筋图"], "结构", "其他"),
        (["图号 A-01", "三层平面图"], "建筑", "平面图"),
        (["图号 S-08", "二层梁平面图"], "结构", "平面图"),
        (["图号 P-03", "给水平面图"], "给排水", "平面图"),
        (["图号 M-02", "风管平面图"], "暖通", "平面图"),
        (["图号 E-06", "插座平面图"], "电气", "平面图"),
        (["4层消防疏散图 1:150"], "建筑", "平面图"),
        (["建筑设计说明"], "其他/未知", "设计说明"),
        (["门窗表"], "其他/未知", "材料表/门窗表"),
        (["图纸目录"], "其他/未知", "目录"),
        (["楼梯大样 1:20"], "建筑", "大样/详图"),
        (["卫生间"], "建筑", "其他"),
    ],
)
def test_classify_title_strings(lines, discipline, sheet):
    got = classify_strings(lines)
    assert got.discipline == discipline, got
    assert got.sheet_type == sheet, got
    if sheet == "平面图" and "1:100" in " ".join(lines):
        assert got.scale == 100
    if sheet == "平面图" and "1:150" in " ".join(lines):
        assert got.scale == 150


def test_unknown_text_stays_on_legacy_policy():
    got = classify_strings(["安装板  1:2", "图号 AZB-001"])
    assert got.discipline == "其他/未知"
    assert policy_for(got).name == "legacy"
    # One room name is evidence, not enough to leave the v1.4.0 path.
    room = classify_strings(["卫生间"])
    assert room.discipline == "建筑"
    assert policy_for(room).name == "legacy"


def test_notes_skip_geometry_rectify():
    pol = policy_for(classify_strings(["建筑设计说明"]))
    assert pol.name == "notes" and pol.snap_mode == "none"


def test_structure_does_not_snap_walls_and_architecture_does():
    base = conflict_plan_pdf()
    arch = convert_bytes(_with_title(base, ["图号 建施-01", "一层平面图 1:100"]), Options(ocr=False))
    struct = convert_bytes(_with_title(base, ["图号 结施-02", "基础平面图"]), Options(ocr=False))
    assert arch.report.sheet["discipline"] == "建筑"
    assert arch.report.sheet["sheet_type"] == "平面图"
    assert arch.report.sheet["policy"] == "arch-plan"
    assert struct.report.sheet["discipline"] == "结构"
    assert struct.report.sheet["policy"] == "structure"
    assert "PDF-derived, not original CAD" == arch.report.provenance
    arch_xs = _gap(_reload(arch))
    struct_xs = _gap(_reload(struct))
    assert len(arch_xs) >= 2 and len(struct_xs) >= 2
    # 201 mm drawn, only the architectural plan snaps to 200.
    assert min(b - a for a, b in zip(arch_xs, arch_xs[1:])) == pytest.approx(200, abs=1e-3)
    thickness = min(b - a for a, b in zip(struct_xs, struct_xs[1:]) if 150 < b - a < 500)
    assert abs(thickness - 200) > 0.5


def test_page_kinds():
    doc, page = _pdf_page()
    empty = classify_page(page)
    assert empty.category == "empty" and empty.refuse
    page.insert_text(pymupdf.Point(40, 40), "only text", fontsize=12)
    assert classify_page(page).category == "text-only"
    doc.close()

    doc, page = _pdf_page()
    shape = page.new_shape()
    m = MM
    shape.draw_rect(pymupdf.Rect(2 * m, 2 * m, 295 * m, 208 * m))
    shape.finish(width=0.3 * m, color=(0, 0, 0))
    shape.commit()
    frame = classify_page(page)
    assert frame.category == "page-frame-only" and frame.refuse
    shape = page.new_shape()
    shape.draw_line(pymupdf.Point(40 * m, 40 * m), pymupdf.Point(120 * m, 40 * m))
    shape.draw_line(pymupdf.Point(40 * m, 80 * m), pymupdf.Point(160 * m, 90 * m))
    shape.draw_line(pymupdf.Point(50 * m, 50 * m), pymupdf.Point(50 * m, 140 * m))
    shape.draw_line(pymupdf.Point(70 * m, 50 * m), pymupdf.Point(180 * m, 150 * m))
    shape.finish(width=0.25 * m, color=(0, 0, 0))
    shape.commit()
    assert classify_page(page).category == "usable-vector"
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 0, 0)).save(buf, format="PNG")
    page.insert_image(pymupdf.Rect(30 * m, 30 * m, 50 * m, 40 * m), stream=buf.getvalue())
    saved = pymupdf.open(stream=doc.tobytes())
    mixed = classify_page(saved[0])
    assert mixed.category == "mixed-vector-raster" and not mixed.refuse
    assert mixed.counts["images"] >= 1
    assert any("位图" in loss for loss in mixed.losses)
    doc.close()


def test_cli_refuses_empty_page(tmp_path):
    pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    pdf.write_bytes(doc.tobytes())
    doc.close()
    assert main([str(pdf), "--json"]) == 2
    assert not pdf.with_suffix(".dxf").exists()


def test_two_wall_masses_split_unless_an_axis_bridges_them():
    left = _rect(20, 40, 140, 150)
    right = _rect(210, 40, 330, 150)
    split = segment(Drawing(400, 220, shapes=[*left, *right]))
    assert len(split.views) == 2
    bridged = segment(Drawing(
        400, 220,
        shapes=[*left, *right, _wall((140, 90), (210, 90), width=0.15)],
    ))
    assert len(bridged.views) == 1


def test_check_labels_axis_spacings_per_view():
    """Two plans whose axis coordinates interleave: a sheet-wide pairing finds no bay."""
    doc = ezdxf.new("R2018", units=ezdxf.units.MM)
    doc.appids.add("PDF2CAD")
    doc.layers.add("PDF_轴线")
    doc.layers.add("PDF_轴号")
    doc.layers.add("PDF_视图")
    msp = doc.modelspace()
    blk = doc.blocks.new("轴号_测试")
    blk.add_circle((0, 0), 4)
    blk.add_attdef("轴号", (0, 0))

    def plan(x0, y, label_a, label_b, bay):
        msp.add_line((x0, y), (x0, y + 800), dxfattribs={"layer": "PDF_轴线"})
        msp.add_line((x0 + bay, y), (x0 + bay, y + 800), dxfattribs={"layer": "PDF_轴线"})
        for x, lab in ((x0, label_a), (x0 + bay, label_b)):
            ref = msp.add_blockref("轴号_测试", (x, y), dxfattribs={"layer": "PDF_轴号"})
            ref.add_auto_attribs({"轴号": lab})
        dim = msp.add_linear_dim(
            base=(x0, y - 400), p1=(x0, y), p2=(x0 + bay, y), dimstyle="Standard",
        )
        dim.render()

    plan(0, 0, "A", "B", 5000)
    plan(2000, 12000, "A", "B", 5000)
    for i, (box, title) in enumerate(
        (((-500, -800, 5600, 2000), "左平面"), ((1500, 10000, 7600, 14000), "右平面")),
        start=1,
    ):
        x0, y0, x1, y1 = box
        frame = msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs={"layer": "PDF_视图"})
        frame.set_xdata("PDF2CAD", [
            (1000, "PDF2CAD_VIEW"), (1070, i), (1000, title),
            (1000, "建筑"), (1000, "平面图"), (1040, 100.0), (1040, 0.8), (1000, "测试"),
        ])
    res = measure.check(doc)
    assert len(res["views"]) == 2
    assert res["axes"]["per_view"] is True
    assert res["axes"]["spacings_labeled"] == 2
    assert res["axes"]["spacings_exact"] == 2
    # The same axes, paired across the whole sheet, do not form those two bays.
    assert res["axes_across_sheet"]["spacings_labeled"] == 0


def test_provenance_block_is_in_the_dxf():
    pg = Page()
    k = SHRINK / 100
    x0, y0 = 30.0, 40.0
    pg.line((x0, y0), (x0 + 3000 * k, y0), width=0.35)
    pg.line((x0, y0 + 2000 * k), (x0 + 3000 * k, y0 + 2000 * k), width=0.35)
    _hdim(pg, x0, x0 + 3000 * k, y0, y0 - 8, "3000")
    # Real text, so this does not depend on OCR.
    raw = pg.save()
    doc = pymupdf.open(stream=raw)
    doc[0].insert_text(pymupdf.Point(40, 16), "图号 建施-01 一层平面图 1:100", fontsize=11, fontname="china-s")
    result = convert_bytes(doc.tobytes(), Options(ocr=False))
    out = _reload(result)
    texts = [t.dxf.text for t in out.modelspace().query("TEXT")]
    assert any("PDF-derived, not original CAD" in t for t in texts)
    roles = roles_in(out)
    frames = [e for e in out.modelspace().query("LWPOLYLINE") if roles.get(e.dxf.layer) == "views"]
    assert frames
    tags = list(frames[0].get_xdata("PDF2CAD"))
    assert any(t.value == "建筑" for t in tags)


def test_truncated_title_loses_to_the_whole_line():
    """A caption OCR splits on a column line must not beat the line read whole."""
    cut = "消防疏散图(6,8层位于防火分区5；10层位于防火分区6;"
    whole = "6,8,10,12层消防疏散图(6,8层位于防火分区5；10层位于防火分区6；12层位于防火分区7)"
    assert _view_title([cut, "12层位于防火分区7)", "6,8,10,", whole]) == whole
    assert _view_title(["4层消防疏散图（4层位于防火分区3）", "注：见图名"]) == "4层消防疏散图（4层位于防火分区3）"


def test_same_scale_views_share_one_map():
    from pdf2cad.views import View
    views = [
        View(1, (0, 0, 10, 10), (0, 0, 10, 10), scale=150),
        View(2, (20, 0, 30, 10), (20, 0, 30, 10), scale=150),
    ]
    assert _separate_maps(views, 150) is False
    views[1].scale = 20
    assert _separate_maps(views, 150) is True

