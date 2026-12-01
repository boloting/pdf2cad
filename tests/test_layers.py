import io
import json

import ezdxf
import pytest

from drawings import plan_pdf
from pdf2cad.cli import main
from pdf2cad.convert import Options, convert_bytes
from pdf2cad.layers import LayerPlan, Ranks, load_overrides, roles_in, text_role
from pdf2cad.model import Drawing, Line, Shape, Style, TextItem


@pytest.mark.parametrize("text, discipline, role", [
    ("±0.000", "建筑", "elevation"),
    ("%%p0.000", "建筑", "elevation"),
    ("-0.050", "建筑", "elevation"),
    ("4.600", "结构", "elevation"),
    ("6.4M2", "建筑", "area"),
    ("12.50㎡", "建筑", "area"),
    ("一层平面图", "建筑", "title"),
    ("1:100", "建筑", "title"),
    ("FM甲1022", "建筑", "door"),
    ("M1022", "建筑", "door"),
    ("C1515", "建筑", "door"),
    ("EL-3", "建筑", "door"),
    (",M1022", "建筑", "door"),
    ("M1522 排风", "建筑", "door"),
    ("前室", "建筑", "room"),
    ("强电", "建筑", "room"),
    ("用水客户服务中心", "建筑", "room"),
    ("1100高栏杆，水平推力>1KN 详见总体详图", "建筑", "note"),
    ("消防控制室", "建筑", "room"),
    ("前室6.4M2", "建筑", "room"),
    ("注：所有门窗洞口尺寸以现场实测为准", "建筑", "note"),
    ("WL1", "电气", "circuit"),
    ("AL1-1", "电气", "equipment"),
    ("BV-3x2.5 SC20 WC", "电气", "cable"),
    ("KL1(2) 300x600", "结构", "member"),
    ("Φ8@200", "结构", "bars"),
    ("2Φ22", "结构", "bars"),
    ("h=120", "结构", "bars"),
    ("JL-1", "给排水", "riser"),
    ("WL-2", "给排水", "riser"),
    ("DN100", "给排水", "pipe"),
    ("1000x400", "暖通", "duct"),
    ("FCU-03", "暖通", "equipment"),
    ("排风", "建筑", "text"),
])
def test_text_role(text, discipline, role):
    assert text_role(text, discipline) == role


def test_door_tags_only_on_architectural_sheets():
    # SC20 is a conduit on an electrical sheet, not a window tag.
    assert text_role("SC20", "电气") != "door"
    assert text_role("WL1", "建筑") != "circuit"


def test_ranks_read_against_the_heaviest_real_pen():
    r = Ranks({0.40: 8.0, 0.20: 18.0, 0.15: 25.0, 0.02: 12.0, 1.0: 0.5})
    # 1.0 mm carries under 3 % of the linework, so 0.40 is the reference.
    assert r.rank(0.40) == "heavy"
    assert r.rank(1.0) == "heavy"
    assert r.rank(0.20) == "medium"
    assert r.rank(0.15) == "light"
    assert r.rank(0.02) == "light"


def test_one_pen_has_no_hierarchy():
    assert Ranks({0.25: 10.0}).rank(0.25) == "medium"
    assert Ranks({0.05: 5.0, 0.1: 5.0}).rank(0.1) == "medium"


def _sheet(discipline, texts=()):
    d = Drawing(width=420, height=297)
    shapes = [
        (Style(None, (0, 0, 0), 0.5), 120),
        (Style(None, (0, 0, 0), 0.25), 200),
        (Style(None, (0, 0, 0), 0.1), 200),
        (Style(None, (0.5, 0.5, 0.5), 0.1), 50),
        (Style(None, (0, 0, 0), 0.5, (3.0, 1.5)), 40),
    ]
    for i, (st, length) in enumerate(shapes):
        y = 50 + 10 * i
        d.shapes.append(Shape([Line((50, y), (50 + length, y))], False, st, id=i))
    for j, s in enumerate(texts):
        d.texts.append(TextItem(s, (100, 200 + 5 * j), 3, 0, None, (0, 0, 0), bbox=(100, 200 + 5 * j, 120, 203 + 5 * j), id=100 + j))
    d.sheet_meta = {"discipline": discipline, "sheet_type": "平面图"}
    return d


def _roles(d):
    plan = LayerPlan(d)
    return [plan.line_role(s.style, s.segs[0].a)[0] for s in d.shapes], plan


def test_architecture_cut_visible_thin():
    roles, plan = _roles(_sheet("建筑"))
    assert roles == ["cut", "visible", "thin", "grey", "hidden"]
    assert plan.name("cut", "建筑") == "建-剖切线"


def test_mep_runs_over_a_thin_base():
    roles, plan = _roles(_sheet("电气"))
    assert roles == ["run", "visible", "base", "base", "run_dashed"]
    assert plan.name("run", "电气") == "电-线路"
    assert plan.name("run", "给排水") == "水-管线"


def test_structure_heavy_pen_is_rebar_only_with_bar_notes():
    roles, _ = _roles(_sheet("结构"))
    assert roles[0] == "cut" and roles[-1] == "unseen"
    roles, plan = _roles(_sheet("结构", ["Φ8@200", "Φ10@150", "2Φ22"]))
    assert roles[0] == "rebar"
    assert plan.name("rebar", "结构") == "结-钢筋"


def test_layer_map_renames_and_recolours(tmp_path):
    f = tmp_path / "map.json"
    f.write_text(json.dumps({"layers": {"建-剖切线": "建-墙体", "建-标注": {"name": "DIM", "color": 3}}}), encoding="utf-8")
    over = load_overrides(f)
    r = convert_bytes(plan_pdf(), Options(layer_map=over))
    assert "建-墙体" in r.report.layers and "建-剖切线" not in r.report.layers
    doc = ezdxf.read(io.StringIO(r.dxf_bytes().decode("utf-8")))
    assert doc.layers.get("DIM").color == 3
    # pdf2cad-check reads roles from the layer description, so renamed layers still count.
    assert roles_in(doc)["DIM"] == "dim"
    assert roles_in(doc)["建-墙体"] == "cut"


def test_helper_layers_do_not_plot_and_lines_follow_layer_colour():
    r = convert_bytes(plan_pdf())
    doc = ezdxf.read(io.StringIO(r.dxf_bytes().decode("utf-8")))
    assert doc.layers.get("建-非打-视图").dxf.plot == 0
    assert doc.layers.get("建-剖切线").dxf.plot == 1
    lines = [e for e in doc.modelspace().query("LINE LWPOLYLINE") if e.dxf.layer == "建-剖切线"]
    assert lines and all(e.dxf.color == 256 for e in lines)


def test_legacy_profile_keeps_v15_names():
    r = convert_bytes(plan_pdf(), Options(layer_profile="legacy"))
    assert {"PDF_标注", "PDF_文字", "PDF_填充", "PDF_视图"} <= set(r.report.layers)
    assert any(n.startswith("PDF_000000_") for n in r.report.layers)
    assert not r.report.layer_roles


def test_cli_layer_flags(tmp_path):
    pdf = tmp_path / "plan.pdf"
    pdf.write_bytes(plan_pdf())
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    assert main([str(pdf), "--layer-map", str(bad)]) == 2
    out = tmp_path / "legacy.dxf"
    assert main([str(pdf), "-o", str(out), "--layers", "legacy"]) == 0
    assert "PDF_标注" in {l.dxf.name for l in ezdxf.readfile(out).layers}
