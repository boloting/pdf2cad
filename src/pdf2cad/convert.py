"""Conversion pipeline: PDF page -> recognized drawing -> DXF document."""

from __future__ import annotations

import io
import math
import re
from typing import Callable
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from statistics import median

import pymupdf
from ezdxf.document import Drawing as DXFDocument

from . import axes, blocks, dims, hatch, ocrtext, rectify
from .dims import parse_value
from .discipline import (
    classify_strings, geometry_features, merge_classification, ocr_clip_strings,
    paper_bbox_to_clip, policy_for,
)
from .extract import extract_page
from .geom import dot, line_angle
from .layers import INTERNAL, LayerPlan
from .model import COMMON_SCALES, Bezier, Drawing, Line, Shape, Style
from .pagecheck import classify_page
from .views import View, segment
from .writer import DIM_REVIEW_LAYER, Writer


@dataclass
class Options:
    page: int = 0
    scale: float | None = None  # model units per paper millimetre; None = detect from dimensions
    dimensions: bool = True
    hatches: bool = True
    blocks: bool = True
    text_height_factor: float = 0.7
    max_arrow_size: float = 8.0
    min_hatch_lines: int = 4
    # Read outlined/stroked lettering with OCR: True, False, or "auto" (when the page
    # has almost no real text and the OCR extra is installed).
    ocr: bool | str = "auto"
    progress: Callable[[float], None] | None = None
    # "standard" = 专业-角色 layers (建-剖切线, 电-线路 …); "legacy" = v1.5 PDF_<colour>_<width>.
    layer_profile: str = "standard"
    # Default layer name -> {name, color, plot}; see layers.load_overrides.
    layer_map: dict | None = None


@dataclass
class Report:
    page: int
    page_count: int
    page_size_mm: tuple[float, float]
    scale: float
    scale_source: str
    pdf_layers: bool
    layers: list[str] = field(default_factory=list)
    entities: dict[str, int] = field(default_factory=dict)
    recognized: dict[str, int] = field(default_factory=dict)
    block_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Dimension-true redraw: flagged labels and residuals (model units are millimetres).
    dimension_check: dict = field(default_factory=dict)
    # v1.5 page kind, provenance, and per-view discipline.
    page_check: dict = field(default_factory=dict)
    provenance: str = "PDF-derived, not original CAD"
    conversion_loss: list[str] = field(default_factory=list)
    sheet: dict = field(default_factory=dict)
    views: list[dict] = field(default_factory=list)
    # Output layer -> role (cut, visible, door, elevation …) for the standard profile.
    layer_roles: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    doc: DXFDocument
    report: Report
    drawing: Drawing

    def dxf_bytes(self) -> bytes:
        buf = io.StringIO()
        self.doc.write(buf)
        return buf.getvalue().encode("utf-8")


def dedupe_lines(d: Drawing, consumed: set[int]) -> int:
    """Remove single lines that lie on top of another line of the same style."""
    groups: dict[tuple, list[Shape]] = defaultdict(list)
    for s in d.shapes:
        if s.id in consumed or not s.is_single_line or not s.stroke:
            continue
        g = s.segs[0]
        a = round(line_angle(g.start(), g.end()), 1) % 180
        r = math.radians(a)
        off = round(dot(g.start(), (-math.sin(r), math.cos(r))), 2)
        groups[(s.style, a, off)].append(s)
    removed = 0
    for (_st, a, _off), lines in groups.items():
        if len(lines) < 2:
            continue
        r = math.radians(a)
        u = (math.cos(r), math.sin(r))
        spans = []
        for s in lines:
            p, q = dot(s.segs[0].start(), u), dot(s.segs[0].end(), u)
            spans.append((min(p, q), max(p, q), s))
        spans.sort(key=lambda x: (x[0], -x[1]))
        keep_hi = -math.inf
        for lo, hi, s in spans:
            if hi <= keep_hi + 1e-3:
                consumed.add(s.id)
                removed += 1
            else:
                keep_hi = max(keep_hi, hi)
    return removed


def strips_to_lines(d: Drawing, consumed: set[int]) -> int:
    """Turn long thin filled rectangles (heavy lines exported as outlines) back into lines.

    Short bars (index-symbol rules, section marks) only count when they are not a fill
    between two drawn lines, such as a thin solid-filled partition.
    """
    edges = None
    n = 0
    for s in d.shapes:
        if s.id in consumed or s.fill is None or not s.closed:
            continue
        if not 4 <= len(s.segs) <= 5 or not all(isinstance(g, Line) for g in s.segs):
            continue
        pts: list = []
        for g in s.segs:
            p = g.start()
            if not pts or math.dist(pts[-1], p) > 1e-3:
                pts.append(p)
        if len(pts) == 5 and math.dist(pts[0], pts[-1]) <= 1e-3:
            pts.pop()
        if len(pts) != 4:
            continue
        sides = [math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        if abs(sides[0] - sides[2]) > 0.02 or abs(sides[1] - sides[3]) > 0.02:
            continue
        k = 0 if sides[0] < sides[1] else 1
        w, length = sides[k], sides[k + 1]
        if w <= 0 or w > 0.8:
            continue
        a = ((pts[k][0] + pts[k + 1][0]) / 2, (pts[k][1] + pts[k + 1][1]) / 2)
        b = ((pts[k + 2][0] + pts[(k + 3) % 4][0]) / 2, (pts[k + 2][1] + pts[(k + 3) % 4][1]) / 2)
        if length < 3.0 or length / w < 12:
            if w > 0.5 or length < 1.0 or length / w < 5:
                continue
            if edges is None:
                edges = _stroke_index(d, consumed)
            longs = [(pts[(k + 1) % 4], pts[(k + 2) % 4]), (pts[(k + 3) % 4], pts[k])]
            if all(_on_edges(p, q, *edges) for p, q in longs):
                continue
        s.segs = [Line(a, b)]
        s.closed = False
        s.style = Style(s.style.layer, s.fill, round(w, 2), s.style.dashes)
        s.fill = None
        s.stroke = True
        n += 1
    return n


def _stroke_index(d: Drawing, consumed: set[int]):
    from shapely.geometry import LineString
    from shapely.strtree import STRtree

    lines = []
    for s in d.shapes:
        if s.id in consumed or not s.stroke:
            continue
        for g in s.segs:
            fl = g.flatten()
            if len(fl) >= 2:
                lines.append(LineString(fl))
    return lines, STRtree(lines)


def _on_edges(p, q, lines, tree, tol: float = 0.05) -> bool:
    """Most of segment p-q runs along drawn strokes."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    seg = LineString([p, q])
    near = [lines[i].buffer(tol) for i in tree.query(seg.buffer(tol))]
    if not near:
        return False
    return seg.difference(unary_union(near)).length <= 0.2 * seg.length


def detect_scale(d: Drawing) -> float | None:
    ratios = []
    for dim in d.linear_dims:
        pv = parse_value(dim.text)
        if pv and dim.measured > 0.5 and pv[0] > 0:
            ratios.append(pv[0] / dim.measured)
    for dim in d.radial_dims:
        pv = parse_value(dim.text)
        if pv and pv[0] > 0:
            ratios.append(pv[0] / (dim.radius * (2 if dim.kind == "diameter" else 1)))
    if not ratios:
        return None
    m = median(ratios)
    agree = [r for r in ratios if abs(r / m - 1) < 0.01]
    if len(agree) < max(1, 0.6 * len(ratios)):
        return None
    m = median(agree)
    for c in COMMON_SCALES:
        for v in (c, 1 / c):
            if abs(m / v - 1) < 0.01:
                return float(v)
    return float(f"{m:.6g}")


def convert_page(doc: pymupdf.Document, opts: Options) -> Result:
    if not 0 <= opts.page < doc.page_count:
        raise ValueError(f"页码超出范围: 共 {doc.page_count} 页")
    page = doc[opts.page]
    d = extract_page(page, opts.text_height_factor)
    consumed: set[int] = set()
    used_texts: set[int] = set()
    warnings: list[str] = []
    checked = classify_page(page)
    warnings.extend(checked.warnings)

    if d.shapes and len(d.texts) < 3:
        if opts.ocr is False or not ocrtext.available():
            warnings.append("页面里没有文字对象。如果图上能看到文字，说明导出时文字被转成了轮廓，只能作为图形保留。")
        else:
            warnings.append("页面里没有文字对象，图上的文字是转曲的轮廓或笔画，已尝试用文字识别还原。")

    axes.polygons_to_circles(d, consumed)
    # Before dimensions, which would take single dashes of an axis as extension lines.
    dashed = axes.merge_dashes(d, consumed)
    if opts.dimensions:
        dims.recognize(d, consumed, used_texts, opts.max_arrow_size)
    if opts.hatches:
        # "+" planting marks laid over lettering would otherwise be read along with it.
        hatch.recognize_dashed(d, consumed)
    ocr_counts = None
    want_ocr = opts.ocr is True or (opts.ocr == "auto" and len(d.texts) < 3 and len(d.shapes) > 0)
    # Bubble labels are read on their own before the page-wide OCR, which reads them poorly.
    eng = ocrtext._get_engine() if want_ocr and ocrtext.available() else None
    axis_counts = axes.recognize(d, consumed, used_texts, eng)
    if want_ocr:
        if ocrtext.available():
            ocr_counts = ocrtext.recognize(d, consumed, opts.progress, page=page)
            if opts.dimensions and ocr_counts["text"]:
                # OCR labels on overall chains beat a wrong stroke-glyph scale (e.g. every
                # short module misread as the same digits → 1:25 instead of 1:150).
                label_scale = dims.infer_scale(d, consumed, opts.max_arrow_size)
                hint = None
                if opts.scale and opts.scale > 0:
                    hint = float(opts.scale)
                elif label_scale:
                    hint = label_scale
                    glyph = getattr(d, "glyph_scale", None)
                    if glyph and abs(glyph / label_scale - 1) > 0.15:
                        dims.prune_dims_disagreeing(d, label_scale)
                else:
                    hint = getattr(d, "glyph_scale", None) or detect_scale(d)
                dims.recognize(d, consumed, used_texts, opts.max_arrow_size, scale=hint, again=True)
        elif opts.ocr is True:
            warnings.append("没有安装文字识别组件（rapidocr-onnxruntime），转曲文字未识别。")
    strips_to_lines(d, consumed)
    if opts.hatches:
        hatch.recognize_solid(d, consumed)
        hatch.recognize_pattern(d, consumed, opts.min_hatch_lines)
        hatch.fit_regions(d, consumed)
        if d.hatches and getattr(d, "fills_under_content", False):
            warnings.append(
                "原图填充画在墙线、文字下面（内容可见），已把填充放到显示底层，避免盖住图纸。"
            )
    dup = dedupe_lines(d, consumed)
    if opts.blocks:
        blocks.recognize(d, consumed)

    regions = segment(d)
    extra_strings: list[str] = []
    captions: dict[int, list[str]] = {}
    allow_crop = opts.ocr is not False and ocrtext.available() and not checked.refuse
    if allow_crop:
        extra_strings.extend(_ocr_quiet_regions(page, d, regions))
        captions = _caption_lines(page, regions.views)
    sheet_cls, view_list = _classify(d, regions.views, regions.title_blocks, extra_strings, captions)
    pol = policy_for(sheet_cls)

    fit = detect_scale(d)
    if opts.scale and opts.scale > 0:
        scale, source = float(opts.scale), "manual"
        fit = fit or scale
    elif fit:
        intended = rectify.intended_scale(fit)
        scale, source = (intended, "dimensions") if intended else (fit, "dimensions")
    else:
        scale, source = 1.0, "default"
        if d.linear_dims:
            warnings.append("标注数值和图上长度对不上同一个比例，已按 1:1（图纸毫米）输出，可手动指定比例。")

    # Fit-to-page PDFs carry plotting noise on every vertex; redraw geometry to the labels.
    check: dict = {}
    # Same-scale plans share column lines. A separate map per view shifts a
    # column by a few millimetres, so a dimension end in one plan no longer
    # meets the geometry (and wall thicknesses leave the 10 mm module).
    # Split the map only when a view really has its own scale.
    split_maps = pol.per_view and _separate_maps(view_list, scale)
    if d.linear_dims and fit and fit > 0 and scale > 0:
        use_fit = fit
        if pol.snap_mode == "none":
            info = rectify.rectify(d, use_fit, scale, snap_mode="none")
        elif split_maps:
            info = rectify.rectify(
                d, use_fit, scale, regions=[v.bbox for v in view_list],
                wall_snap=pol.wall_snap, snap_mode=pol.snap_mode, door_logic=pol.door_logic,
            )
        elif pol.name == "legacy" or (pol.snap_mode == "all" and pol.wall_snap is not False):
            # One map for the whole sheet, including several plans at the same scale.
            info = rectify.rectify(d, use_fit, scale)
        else:
            info = rectify.rectify(
                d, use_fit, scale, wall_snap=pol.wall_snap,
                snap_mode=pol.snap_mode, door_logic=pol.door_logic,
            )
        check = {k: info[k] for k in ("conflicts", "residuals", "stations_x", "stations_y")}
        k_fit = use_fit / scale
        for v in view_list:
            v.bbox = tuple(c * k_fit for c in v.bbox)
            v.core = tuple(c * k_fit for c in v.core)
        regions.title_blocks = [tuple(c * k_fit for c in b) for b in regions.title_blocks]
        n_used = info["horiz"] + info["vert"]
        if n_used:
            head = (
                f"PDF 按“适合纸张”打印后量得约 1:{fit:g}，图签比例是 1:{scale:g}，已按 1:{scale:g} 复原。"
                if abs(fit / scale - 1) > 1e-6 else ""
            )
            walls = info["residuals"].get("walls", {}).get("snapped", 0)
            scope = "各视图分别" if split_maps else ""
            warnings.append(
                head + f"已用 {n_used} 条互相一致的正交标注把轴线和墙线{scope}重绘到标注尺寸（模型单位毫米），"
                + (f"并把 {walls} 处墙面对齐到整 10 毫米的墙厚，" if walls else "")
                + "在 CAD 里量到的长度与图上标注一致。"
            )
        elif abs(fit / scale - 1) > 1e-6 and pol.snap_mode != "none":
            warnings.append(
                f"按标注数值反推出的比例是 1:{fit:g}，不是标准比例，PDF 可能是缩放打印的（例如“适合纸张”）。"
                f"已按图签比例 1:{scale:g} 输出。"
            )
        elif pol.snap_mode == "none" and abs(fit / scale - 1) > 1e-6:
            warnings.append(f"说明或表格按 1:{scale:g} 放置，没有改动图线。")
        if info["conflicts"]:
            warnings.append(_conflict_warning(info["conflicts"]))
    names = [v.title for v in view_list if v.title]
    warnings.append(
        f"专业 {sheet_cls.discipline}，图别 {sheet_cls.sheet_type}"
        f"（置信度 {sheet_cls.confidence:.0%}），视图 {len(view_list)} 个"
        + (f"：{'、'.join(names)}" if names else "")
        + "。"
    )
    if ocr_counts and ocr_counts["text"]:
        msg = f"用文字识别把 {ocr_counts['text']} 处转曲文字还原成了可编辑文字。"
        if ocr_counts["review"]:
            msg += f"其中 {ocr_counts['review']} 处把握不大，放在“PDF_文字_待核对”图层，请在 CAD 里核对。"
        if getattr(d, "ocr_dims", 0):
            msg += f"识别出的数字里有 {d.ocr_dims} 个和图上尺寸对得上，已重建为标注。"  # type: ignore[attr-defined]
        warnings.append(msg)
    glyph_dims = getattr(d, "glyph_dims", 0)
    if glyph_dims:
        warnings.append(f"有 {glyph_dims} 个标注的数字是转曲的笔画，已按字形自动识别并重建为标注对象。")

    if axis_counts["bubbles"]:
        warnings.append(
            f"识别出 {axis_counts['bubbles']} 个轴号，已做成带“轴号”属性的图块（双击可改编号），"
            f"连着轴号的 {axis_counts['lines']} 条轴线放在“{axes.AXIS_LAYER}”图层。"
        )
    if dashed:
        warnings.append(f"把 {dashed} 条被拆成一段段短划的点划线、虚线合并成了整条线，并配上对应线型。")
    if not d.has_pdf_layers and opts.layer_profile == "standard":
        warnings.append(
            "PDF 没有图层信息，已按“专业-角色”分层：图线按本视图线宽的粗细档分为剖切线、看线、细线等"
            "（机电图分为线路和底图，结构图有配筋标注时粗线为钢筋），文字按内容分为标高、门窗编号、房名、说明等。"
        )
    elif not d.has_pdf_layers:
        warnings.append("PDF 没有图层信息，已按颜色和线宽分层，标注、文字、填充各自单独成层。")
    if dup:
        warnings.append(f"去掉了 {dup} 条完全重叠的重复线。")

    losses = list(checked.losses)
    if checked.counts.get("text_chars", 0) < 8 and d.shapes:
        if opts.ocr is False or not ocrtext.available():
            losses.append("转曲文字未还原")
        else:
            losses.append("转曲文字仅部分经 OCR 还原，未识别的轮廓仍是图形")
    n_spline = sum(1 for s in d.shapes if any(isinstance(g, Bezier) for g in s.segs))
    if n_spline:
        losses.append(f"未拟合的曲线保留为样条（{n_spline} 条）")
    losses.append("标注与几何没有关联（由 PDF 重建，不是原始 CAD）")
    for v in view_list:
        if v.scale is None and source != "default":
            v.scale = scale
    d.provenance = "PDF-derived, not original CAD"
    d.conversion_loss = losses
    d.page_meta = checked.to_dict()
    d.sheet_meta = {**sheet_cls.to_dict(), "policy": pol.name}
    d.view_meta = [v.to_dict() for v in view_list]
    d.title_blocks = list(regions.title_blocks)

    plan = None
    if opts.layer_profile == "standard":
        plan = LayerPlan(d, consumed, opts.layer_map)
        warnings = [_shown_layers(w, plan) for w in warnings]
    w = Writer(d, scale, layer_by_type=not d.has_pdf_layers, plan=plan)
    dxf = w.write(consumed, used_texts)

    entities = Counter(e.dxftype() for e in dxf.modelspace())
    recognized = {
        "线性标注": len(d.linear_dims),
        "半径/直径标注": len(d.radial_dims),
        "引线": len(d.leaders),
        "实心填充": sum(1 for h in d.hatches if h.solid),
        "图案填充": sum(1 for h in d.hatches if not h.solid),
        "图块定义": len(d.blocks),
        "图块引用": len(d.inserts),
        "轴号": len(d.axis_bubbles),
        "轴线": axis_counts["lines"],
        "文字": sum(1 for t in d.texts if t.id not in used_texts) + len(d.leaders),
        "圆": w.counts.get("CIRCLE", 0) + w.block_entity_counts.get("CIRCLE", 0),
        "圆弧": w.counts.get("ARC", 0) + w.block_entity_counts.get("ARC", 0),
        "样条曲线": w.counts.get("SPLINE", 0) + w.block_entity_counts.get("SPLINE", 0),
    }
    report = Report(
        page=opts.page, page_count=doc.page_count,
        page_size_mm=(round(d.width, 1), round(d.height, 1)), scale=scale, scale_source=source,
        pdf_layers=d.has_pdf_layers, layers=sorted(l.dxf.name for l in dxf.layers),
        entities=dict(sorted(entities.items())), recognized=recognized,
        block_names=[b.name for b in d.blocks], warnings=warnings, dimension_check=check,
        page_check=d.page_meta, provenance=d.provenance, conversion_loss=list(d.conversion_loss),
        sheet=d.sheet_meta, views=list(d.view_meta),
        layer_roles={l.dxf.name: plan.used[l.dxf.name] for l in dxf.layers if plan and l.dxf.name in plan.used},
    )
    return Result(dxf, report, d)


def _shown_layers(msg: str, plan: LayerPlan) -> str:
    """Messages name the converter's internal layers; show the names written to the DXF."""
    for internal, role in INTERNAL.items():
        if f"“{internal}”" in msg:
            msg = msg.replace(f"“{internal}”", f"“{plan.name(role)}”")
    return msg


def _conflict_warning(conflicts: list[dict]) -> str:
    def name(c: dict) -> str:
        span = f"{c['from']}–{c['to']} 轴" if c["from"] and c["to"] else f"{'横向' if c['axis'] == 'x' else '竖向'}"
        why = "和其它标注对不上" if c["reason"] == "labels" else "和图上画的长度对不上"
        return f"{span}标“{c['text']}”实为 {c['drawn']:g}（{why}）"

    groups: dict[str, int] = Counter(name(c) for c in sorted(
        conflicts, key=lambda c: (c["from"] is None, -abs(c["deviation"]))
    ))
    shown = [f"{k}×{n}" if n > 1 else k for k, n in list(groups.items())[:6]]
    more = f"等 {len(conflicts)} 处" if len(groups) > len(shown) else ""
    return (
        f"有 {len(conflicts)} 个标注数值和图面不一致，没有硬改图形去迁就："
        + "；".join(shown) + more
        + f"。这些标注保留图上画的位置，显示原标注文字，放在“{DIM_REVIEW_LAYER}”图层，请核对。"
    )


def convert_bytes(data: bytes, opts: Options | None = None) -> Result:
    opts = opts or Options()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return convert_page(doc, opts)


def convert_file(path: str, opts: Options | None = None) -> Result:
    opts = opts or Options()
    with pymupdf.open(path) as doc:
        return convert_page(doc, opts)


_CJK = re.compile(r"[\u4e00-\u9fff]")
_TITLE = re.compile(r"平面|立面|剖面|大样|详图|疏散|系统|说明|目录|总平面|图")


def _cjk_in(texts, box=None) -> int:
    n = 0
    for t in texts:
        if box is not None and not _in_box(t.center, box):
            continue
        n += len(_CJK.findall(t.text))
    return n


def _in_box(p, box) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def _ocr_quiet_regions(page, d: Drawing, regions) -> list[str]:
    """Title-block and view-caption crops, only where page OCR left no Chinese."""
    found: list[str] = []
    boxes = list(regions.title_blocks)
    for v in regions.views:
        # The band under the wall core is where the view name usually sits.
        band = (v.bbox[0], v.bbox[1], v.bbox[2], min(v.core[1] + 6.0, v.bbox[3]))
        if band[3] - band[1] >= 8:
            boxes.append(band)
    for box in boxes:
        if _cjk_in(d.texts, box) >= 4:
            continue
        try:
            clip = paper_bbox_to_clip(page, box) & page.rect
        except Exception:
            continue
        if clip.is_empty or clip.width < 12 or clip.height < 12:
            continue
        for text in ocr_clip_strings(page, clip):
            found.append(text)
            if _TITLE.search(text) and _cjk_in(d.texts, box) < 2:
                _park_text(d, text, box)
    return found


def _park_text(d: Drawing, text: str, box) -> None:
    from .model import TextItem
    cy = (box[1] + box[3]) / 2
    d.texts.append(TextItem(
        text=text[:80], insert=(box[0] + 1.5, cy), height=3.0, rotation=0.0,
        layer=None, color=(0.1, 0.1, 0.1), font="ocr",
        bbox=(box[0], cy - 1.5, min(box[2], box[0] + 80), cy + 1.5),
        width=min(70.0, 3.0 * max(1, len(text))), id=len(d.texts),
    ))


_NAME = re.compile(r"(平面图|立面图|剖面图|疏散图|大样图|详图|总平面图|系统图|门窗表)")


def _separate_maps(views: list[View], scale: float) -> bool:
    """True when views are large enough to disagree and do not share one scale."""
    if len(views) < 2 or not scale:
        return False
    own = [v.scale for v in views if v.scale and abs(v.scale / scale - 1.0) > 0.02]
    return len(own) > 0


def _caption_band(v: View) -> tuple[float, float, float, float]:
    """The strip under a plan, where the view name is usually written."""
    x0 = min(v.bbox[0], v.core[0]) - 20.0
    x1 = max(v.bbox[2], v.core[2]) + 20.0
    return (x0, v.core[1] - 48.0, x1, v.core[1] + 8.0)


def _caption_lines(page, views: list[View]) -> dict[int, list[str]]:
    """Read each view name from the sheet pixels, so a line the glyph OCR split is whole."""
    out: dict[int, list[str]] = {}
    for v in views:
        band = _caption_band(v)
        if band[2] - band[0] < 20 or band[3] - band[1] < 8:
            continue
        try:
            clip = paper_bbox_to_clip(page, band) & page.rect
        except Exception:
            continue
        if clip.is_empty or clip.width < 12 or clip.height < 8:
            continue
        lines = [t for t in ocr_clip_strings(page, clip) if t]
        if lines:
            out[v.index] = lines
    return out


def _balanced(text: str) -> bool:
    return text.count("（") + text.count("(") == text.count("）") + text.count(")")


def _view_title(texts: list[str]) -> str:
    """The drawing name, not a note or a fragment cut off in the middle."""
    ranked = []
    for raw in texts:
        s = " ".join(raw.split())
        if not _CJK.search(s) or len(s) > 100 or s.startswith("注"):
            continue
        if "见图" in s or s.startswith("说明"):
            continue
        m = _NAME.search(s)
        if not m:
            continue
        score = 0
        if "疏散图" in s or s.endswith(m.group(1)):
            score += 4
        if re.search(r"\d+\s*层|一层|二层|三层|地下|首层", s):
            score += 2
        if len(s) <= 28:
            score += 1
        if not _balanced(s) or s.endswith((";", "；", ",", "，", "、", "(", "（")):
            score -= 6
        ranked.append((score, len(s), s))
    if not ranked:
        return ""
    ranked.sort(reverse=True)
    return ranked[0][2]


def _classify(d: Drawing, views: list[View], title_blocks, extra: list[str], captions: dict[int, list[str]] | None = None):
    geo = geometry_features(d)
    title_txt = [t.text for t in d.texts if any(_in_box(t.center, b) for b in title_blocks)]
    title_txt += extra
    sheet = classify_strings(title_txt, geo, weight=2 if title_txt else 1)
    body = classify_strings([t.text for t in d.texts] + extra, None, weight=1)
    sheet = merge_classification(sheet, body)
    for v in views:
        local_txt = [t.text for t in d.texts if _in_box(t.center, v.bbox)]
        local_txt += list((captions or {}).get(v.index, []))
        local = classify_strings(local_txt, None, weight=1)
        merged = merge_classification(sheet, local)
        v.discipline = merged.discipline
        v.sheet_type = merged.sheet_type if local.sheet_score >= 4 else sheet.sheet_type
        v.scale = local.scale or sheet.scale
        v.confidence = merged.confidence
        v.evidence = merged.evidence[:8]
        v.title = _view_title(local_txt)
        if not v.title and len(views) == 1:
            v.title = _view_title(title_txt)
        if sheet.sheet_type != "其他" and local.sheet_score < 4:
            v.sheet_type = sheet.sheet_type
        if local.discipline_score < 3:
            v.discipline = sheet.discipline
            v.confidence = sheet.confidence
    if not views:
        box = (0.0, 0.0, d.width, d.height)
        views = [View(1, box, box, scale=sheet.scale, discipline=sheet.discipline,
                      sheet_type=sheet.sheet_type, confidence=sheet.confidence, evidence=sheet.evidence)]
    return sheet, views
