"""Output layers by role: line-weight rank for geometry, content for text.

Two profiles:

- ``standard``: 「专业-角色」 names such as 建-剖切线, 电-线路, 结-钢筋, 建-标高, 建-符号-门窗编号.
  The prefix follows the discipline of the view an entity sits in. Each layer has its own
  colour, and the converter's helper layers (views, provenance) do not plot.
- ``legacy``: the v1.5 names (PDF_<colour>_<width>, PDF_标注, PDF_文字 …).

Line roles come from each view's own line weights, ranked against the heaviest weight
that carries a real share of the linework, so the rule holds for any office's pen table.
What a rank means depends on the discipline: in architecture the heaviest pen is the cut
outline; on MEP sheets it is the system's own runs over a thin or grey architectural
base; on structural sheets it is reinforcement when the view is annotated with bars.

Layers carry their role in the layer description (``pdf2cad:<role>``) so pdf2cad-check
can read any naming, including names a user remapped with --layer-map.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .axes import AXIS_LAYER, BUBBLE_LAYER
from .model import Color, Drawing, Style, TextItem

PROFILES = ("standard", "legacy")
ROLE_TAG = "pdf2cad:"

# Internal names used while recognising; the writer maps them to the profile's names.
TEXT_REVIEW = "PDF_文字_待核对"
DIM_REVIEW = "PDF_标注_待核对"
SOURCE = "PDF_来源"
VIEWS = "PDF_视图"
INTERNAL = {
    AXIS_LAYER: "axis", BUBBLE_LAYER: "bubble", TEXT_REVIEW: "text_review",
    DIM_REVIEW: "dim_review", SOURCE: "source", VIEWS: "views",
}
LEGACY_NAMES = {
    **{name: role for name, role in INTERNAL.items()},
    "PDF_标注": "dim", "PDF_文字": "text", "PDF_填充": "hatch",
}

PREFIX = {"建筑": "建", "结构": "结", "给排水": "水", "暖通": "暖", "电气": "电", "总图": "总"}
MEP = {"给排水", "暖通", "电气"}


@dataclass(frozen=True)
class RoleSpec:
    suffix: str
    color: int
    plot: bool = True
    shared: str = ""  # a fixed prefix instead of the discipline's (通- for the sheet frame)


ROLES: dict[str, RoleSpec] = {
    # Line roles.
    "cut": RoleSpec("剖切线", 7),
    "visible": RoleSpec("看线", 3),
    "thin": RoleSpec("细线", 8),
    "grey": RoleSpec("灰线", 9),
    "hidden": RoleSpec("虚线", 6),
    "center": RoleSpec("点划线", 1),
    "base": RoleSpec("底图", 8),
    "run": RoleSpec("线路", 2),
    "run_dashed": RoleSpec("线路-虚线", 6),
    "rebar": RoleSpec("钢筋", 1),
    "unseen": RoleSpec("不可见线", 6),
    "frame": RoleSpec("图框", 7, shared="通"),
    # Annotation roles.
    "axis": RoleSpec("轴线", 1),
    "bubble": RoleSpec("轴号", 1),
    "dim": RoleSpec("标注", 1),
    "dim_review": RoleSpec("标注-待核对", 6),
    "hatch": RoleSpec("填充", 9),
    "text": RoleSpec("文字", 4),
    "text_review": RoleSpec("文字-待核对", 6),
    "elevation": RoleSpec("标高", 1),
    "area": RoleSpec("符号-面积", 4),
    "title": RoleSpec("图名", 2),
    "note": RoleSpec("说明", 4),
    "titleblock": RoleSpec("图签", 7, shared="通"),
    "door": RoleSpec("符号-门窗编号", 13),
    "room": RoleSpec("符号-房名", 13),
    "circuit": RoleSpec("回路编号", 2),
    "cable": RoleSpec("线缆规格", 4),
    "equipment": RoleSpec("设备编号", 3),
    "member": RoleSpec("构件编号", 3),
    "bars": RoleSpec("配筋", 2),
    "riser": RoleSpec("立管编号", 3),
    "pipe": RoleSpec("管径", 4),
    "duct": RoleSpec("风管尺寸", 4),
    # Converter helpers.
    "views": RoleSpec("非打-视图", 4, plot=False),
    "source": RoleSpec("非打-来源", 8, plot=False),
}

# Plumbing and HVAC drawings call their runs 管线.
_RUN_WORD = {"给排水": "管线", "暖通": "管线"}

# -- text content ---------------------------------------------------------------------------

_ELEVATION = re.compile(r"^(?:H\s*[+\-]?\s*)?(?:%%[pP]|±|[+\-])?\s?\d{1,3}\.\d{3}(?:\s*[(（].{0,6}[)）])?$")
_AREA = re.compile(r"(?:^S\s*=\s*)?\d+(?:\.\d+)?\s*(?:m2|M2|m²|M²|㎡|平方米)$")
_SCALE_ONLY = re.compile(r"^(?:比例\s*)?1\s*[:：]\s*\d{1,5}$")
_TITLE = re.compile(r"(?:平面图|立面图|剖面图|大样图?|详图|节点|系统图|布置图|示意图)(?:\s*1\s*[:：]\s*\d+)?$")
_NOTE_HEAD = re.compile(r"^(?:注|说明|备注)\s*[:：]|^\d{1,2}\s*[.、．]\s*[\u4e00-\u9fff]")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_DOOR = re.compile(r"^[A-Z]{0,4}[MC][甲乙丙丁]?(?:-\d{1,3}[a-z]?|\d{3,5}[a-zA-Z]?)$")
# Elevator, stair and similar tags drawn in the same symbol (EL-1, ST-2, WC-3).
_TAG = re.compile(r"^[A-Z]{1,3}-\d{1,3}[a-zA-Z]?$")
# A door number with OCR debris or a neighbouring word: ",M1022", "M1522 排风".
_DOOR_IN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{0,3}[MC][甲乙丙丁]?\d{4}(?![\d.])")
_ROOM_END = re.compile(
    r"(?:室|间|厅|房|道|廊|台|井|库|区|堂|梯|所|站|馆|店|院|池|坑|仓|位|阳台|露台|平台|前室|门斗|大堂|电梯|楼梯"
    r"|中心|强电|弱电|辅助|储藏|管井|设备)"
    r"(?:\s*[0-9A-Za-z]{1,3})?$"
)
_ROOM_BODY = re.compile(r"^[\u4e00-\u9fff（）()]{1,10}")

_ELEC_CIRCUIT = re.compile(r"^(?:W[LPEXCYS]?E?|N|M)\d{1,3}(?:\s*[-~,，、]\s*\d{1,3})*$")
_ELEC_CABLE = re.compile(
    r"(?:^|[^A-Za-z])(?:BV|BVR|BYJ|YJV|YJY|KVV|RVS|RVV|RYJS|NH|ZR|ZB|ZC|WDZ[A-Z]*|ZAN|ZBN)[-\s]"
    r"|(?:SC|JDG|KBG|PC|MT|RC)\s?\d{2,3}\b|\d+\s*[x×X*]\s*\d+(?:\.\d+)?\s*\+|桥架"
)
_ELEC_EQUIP = re.compile(r"^\d*A(?:L|P|T|W|X|C|LE|PE|TE)[A-Z]?\d*(?:-[A-Z0-9]+)*$")
_STRUCT_MEMBER = re.compile(
    r"^(?:WKL|KZL|KL|JZL|XL|LL|AL|BKL|JL|L|KZ|XZ|LZ|QZ|GZ|YBZ|GBZ|YJZ|AZ|Q|LB|WB|XB|YB|TB|PTB|DJ|CT|ZH|B)"
    r"\d{1,3}[a-zA-Z]?(?:\s*\(\d{1,2}[AB]?\))?"
)
_STRUCT_BARS = re.compile(
    r"[ΦφØ⌀]\s?\d{1,2}\s*@\s*\d{2,3}|\d{1,2}\s?[ΦφØ⌀]\s?\d{1,2}|(?<![A-Za-z])[hH]\s*=\s*\d{2,4}"
    r"|X\s*&\s*Y|(?<![A-Za-z])[GN]\s?\d\s?[ΦφØ⌀]"
)
_PLUMB_RISER = re.compile(r"^(?:[A-Z]{1,3})L\s?-\s?\d{1,3}[a-zA-Z']?$")
_PLUMB_PIPE = re.compile(r"(?:^|[^A-Za-z])(?:DN|De|dn|de)\s?\d{2,4}|(?<![A-Za-z])i\s*=\s*0?\.\d+")
_HVAC_DUCT = re.compile(r"^\d{2,4}\s*[x×X*]\s*\d{2,4}$|^[ΦφØ⌀]\s?\d{2,4}$")
_HVAC_EQUIP = re.compile(r"^(?:FCU|AHU|PAU|MAU|EF|SF|PF|PY|JY|XF|FP|ERV|HRV|VRV|KT|SEF|PEF)[-\d]")


def text_role(text: str, discipline: str, sheet_type: str = "") -> str:
    """Role of one text item from what it says; 'text' when nothing specific fits."""
    s = text.strip()
    if not s:
        return "text"
    compact = re.sub(r"\s+", "", s)
    if discipline == "电气":
        if _ELEC_EQUIP.match(compact):
            return "equipment"
        if _ELEC_CIRCUIT.match(compact):
            return "circuit"
        if _ELEC_CABLE.search(s):
            return "cable"
    elif discipline == "结构":
        if _STRUCT_MEMBER.match(compact) and not _CJK.search(compact[:2]):
            return "member"
        if _STRUCT_BARS.search(s):
            return "bars"
    elif discipline == "给排水":
        if _PLUMB_RISER.match(compact):
            return "riser"
        if _PLUMB_PIPE.search(s):
            return "pipe"
    elif discipline == "暖通":
        if _HVAC_EQUIP.match(compact):
            return "equipment"
        if _HVAC_DUCT.match(compact):
            return "duct"
    if _ELEVATION.match(compact):
        return "elevation"
    if _AREA.search(compact) and not _ROOM_BODY.match(compact):
        return "area"
    if _SCALE_ONLY.match(compact) or (
        len(compact) <= 16 and _TITLE.search(compact) and not re.search(r"[，,。;；]|见", compact)
    ):
        return "title"
    if discipline in ("建筑", "其他/未知", ""):
        if _DOOR.match(compact) or _TAG.match(compact) or (len(compact) <= 16 and _DOOR_IN.search(compact)):
            return "door"
        if len(compact) <= 12 and _ROOM_BODY.match(compact) and (
            _ROOM_END.search(_AREA.sub("", compact)) or _AREA.search(compact)
        ):
            return "room"
    if len(compact) >= 16 or _NOTE_HEAD.match(compact):
        return "note"
    return "text"


# -- line weight ranks ----------------------------------------------------------------------

def _grey(c: Color | None) -> str:
    """'dark', 'grey', 'white' or 'colour'."""
    if c is None:
        return "dark"
    r, g, b = c
    if max(r, g, b) - min(r, g, b) > 0.08:
        return "colour"
    v = (r + g + b) / 3
    if v < 0.2:
        return "dark"
    if v > 0.9:
        return "white"
    return "grey"


class Ranks:
    """Heavy / medium / light from one view's line weights, weighted by length."""

    MIN_SHARE = 0.03

    def __init__(self, weights: dict[float, float]) -> None:
        total = sum(weights.values())
        groups: list[list[float]] = []
        share: list[float] = []
        for w in sorted(weights):
            if groups and w <= groups[-1][-1] * 1.15 + 0.005:
                groups[-1].append(w)
                share[-1] += weights[w]
            else:
                groups.append([w])
                share.append(weights[w])
        self.heavy = 0.0
        self.flat = len(groups) < 2 or total <= 0
        if not self.flat:
            real = [g for g, sh in zip(groups, share) if sh >= self.MIN_SHARE * total and g[-1] > 0]
            self.heavy = max(g[-1] for g in (real or groups))
            # A sheet drawn with one thin pen (or only hairlines) has no hierarchy to read.
            self.flat = self.heavy < 0.13

    def rank(self, width: float) -> str:
        if self.flat:
            return "medium"
        r = width / self.heavy
        if r >= 0.8:
            return "heavy"
        if r >= 0.45:
            return "medium"
        return "light"


def _dash_kind(dashes: tuple[float, ...]) -> str:
    return "center" if len(dashes) >= 4 else "hidden"


# -- the plan ---------------------------------------------------------------------------------

@dataclass
class _View:
    bbox: tuple[float, float, float, float]
    discipline: str
    sheet_type: str
    title: str
    ranks: Ranks | None = None
    bars: bool = False


def _inside(p, box, pad: float = 0.0) -> bool:
    return box[0] - pad <= p[0] <= box[2] + pad and box[1] - pad <= p[1] <= box[3] + pad


def load_overrides(path: str | Path | None) -> dict[str, dict]:
    """--layer-map JSON: {"建-剖切线": "建-墙体", "电-线路": {"name": "E-WIRE", "color": 2}}.

    Keys are the default names this profile would write; a top-level "layers" object is
    accepted too. Values are a new name or {name, color, plot}.
    """
    if not path:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("layers"), dict):
        raw = raw["layers"]
    if not isinstance(raw, dict):
        raise ValueError("图层映射文件应是 JSON 对象：{\"默认层名\": \"新层名\" 或 {name, color, plot}}")
    out: dict[str, dict] = {}
    for key, val in raw.items():
        if isinstance(val, str):
            out[str(key)] = {"name": val}
        elif isinstance(val, dict):
            out[str(key)] = {k: val[k] for k in ("name", "color", "plot") if k in val}
        else:
            raise ValueError(f"图层映射“{key}”的值应是层名或对象")
    return out


class LayerPlan:
    """Decides each entity's output layer for the standard profile."""

    def __init__(self, d: Drawing, consumed: set[int] | None = None, overrides: dict[str, dict] | None = None):
        self.d = d
        self.overrides = overrides or {}
        sheet = d.sheet_meta or {}
        self.discipline = str(sheet.get("discipline") or "其他/未知")
        self.sheet_type = str(sheet.get("sheet_type") or "")
        self.views: list[_View] = []
        for v in d.view_meta or []:
            box = v.get("bbox_mm") or v.get("bbox")
            if not box or len(box) != 4:
                continue
            disc = str(v.get("discipline") or "")
            if disc in ("", "其他/未知"):
                disc = self.discipline
            self.views.append(_View(tuple(float(c) for c in box), disc, str(v.get("sheet_type") or ""),
                                    str(v.get("title") or "")))
        # Dense lettering inside a plan can look like a title block; only boxes clear of
        # every view are taken as one.
        self.title_blocks = [
            tuple(b) for b in (getattr(d, "title_blocks", None) or [])
            if not any(_inside(_center(b), v.bbox) for v in self.views)
        ]
        consumed = consumed or set()
        self.frames = frame_ids(d, consumed)
        per_view: list[dict[float, float]] = [dict() for _ in self.views]
        sheet_w: dict[float, float] = {}
        for s in d.shapes:
            if s.id in consumed or s.id in self.frames or not s.stroke or s.style.layer is not None:
                continue
            if _grey(s.style.color) in ("grey", "white"):
                continue
            length = sum(g.length for g in s.segs if hasattr(g, "length")) or _span(s.bbox())
            w = round(s.style.width, 2)
            sheet_w[w] = sheet_w.get(w, 0.0) + length
            i = self._view_index(_center(s.bbox()))
            if i is not None:
                per_view[i][w] = per_view[i].get(w, 0.0) + length
        self.sheet_ranks = Ranks(sheet_w)
        for v, weights in zip(self.views, per_view):
            # A small view with little linework reads its ranks from the whole sheet.
            v.ranks = Ranks(weights) if sum(weights.values()) > 0.15 * sum(sheet_w.values()) else self.sheet_ranks
        # On a structural view the heavy pen is reinforcement only where bars are annotated.
        bar_notes = [0] * len(self.views)
        sheet_notes = 0
        for t in d.texts:
            if not _STRUCT_BARS.search(t.text):
                continue
            sheet_notes += 1
            i = self._view_index(t.center)
            if i is not None:
                bar_notes[i] += 1
        for v, n in zip(self.views, bar_notes):
            v.bars = n >= 3
        self.sheet_bars = sheet_notes >= 3
        self.used: dict[str, str] = {}
        self.specs: dict[str, tuple[int, bool]] = {}

    # -- lookups ------------------------------------------------------------------------
    def _view_index(self, p) -> int | None:
        best, area = None, None
        for i, v in enumerate(self.views):
            if _inside(p, v.bbox):
                a = (v.bbox[2] - v.bbox[0]) * (v.bbox[3] - v.bbox[1])
                if area is None or a < area:
                    best, area = i, a
        return best

    def _where(self, at) -> tuple[str, str, Ranks, bool]:
        i = self._view_index(at) if at is not None else None
        if i is None:
            return self.discipline, self.sheet_type, self.sheet_ranks, self.sheet_bars
        v = self.views[i]
        return v.discipline, v.sheet_type, v.ranks or self.sheet_ranks, v.bars

    def in_title_block(self, at) -> bool:
        return at is not None and any(_inside(at, b, 1.0) for b in self.title_blocks)

    def name(self, role: str, discipline: str | None = None) -> str:
        spec = ROLES[role]
        disc = discipline if discipline is not None else self.discipline
        prefix = spec.shared or PREFIX.get(disc, "建")
        suffix = spec.suffix
        if role in ("run", "run_dashed") and disc in _RUN_WORD:
            suffix = suffix.replace("线路", _RUN_WORD[disc])
        default = f"{prefix}-{suffix}"
        o = self.overrides.get(default, {})
        out = str(o.get("name") or default)
        self.used[out] = role
        self.specs[out] = (int(o.get("color", spec.color)), bool(o.get("plot", spec.plot)))
        return out

    # -- roles --------------------------------------------------------------------------
    def line_role(self, style: Style, at, frame: bool = False) -> tuple[str, str]:
        disc, _sheet, ranks, bars = self._where(at)
        if frame or self.in_title_block(at):
            return "frame", disc
        tone = _grey(style.color)
        rank = ranks.rank(style.width)
        if disc in MEP:
            if style.dashes and rank != "light" and tone not in ("grey", "white"):
                return ("center" if _dash_kind(style.dashes) == "center" else "run_dashed"), disc
            if tone in ("grey", "white") or rank == "light":
                return "base", disc
            return ("run" if rank == "heavy" else "visible"), disc
        if style.dashes:
            kind = _dash_kind(style.dashes)
            if disc == "结构" and kind == "hidden":
                return "unseen", disc
            return kind, disc
        if tone in ("grey", "white"):
            return "grey", disc
        if rank == "heavy":
            return ("rebar" if disc == "结构" and bars else "cut"), disc
        return ("visible" if rank == "medium" else "thin"), disc

    def text_role(self, t: TextItem) -> tuple[str, str]:
        disc, sheet, _r, _b = self._where(t.center)
        if self.in_title_block(t.center):
            return "titleblock", disc
        titles = {v.title.strip() for v in self.views if v.title}
        if t.text.strip() in titles:
            return "title", disc
        return text_role(t.text, disc, sheet), disc

    def layer_for(self, layer: str | None, kind: str, style: Style | None = None, at=None,
                  text: TextItem | None = None, frame: bool = False) -> str:
        if layer in INTERNAL:
            role = INTERNAL[layer]
            disc = self._where(at)[0] if role in ("axis", "bubble") else self.discipline
            return self.name(role, disc)
        if layer:
            return layer
        if kind == "dim":
            return self.name("dim", self._where(at)[0])
        if kind == "hatch":
            return self.name("hatch", self._where(at)[0])
        if kind == "text" and text is not None:
            role, disc = self.text_role(text)
            return self.name(role, disc)
        if kind == "text":
            return self.name("text", self._where(at)[0])
        if style is None:
            return self.name("visible", self._where(at)[0])
        role, disc = self.line_role(style, at, frame)
        return self.name(role, disc)

    def entity_color(self, color: Color | None, layer: str) -> dict:
        """Dark linework takes the layer colour; grey, white and true colours stay explicit."""
        from .writer import color_attribs
        if layer in self.specs and _grey(color) == "dark":
            return {"color": self.specs[layer][0]}
        return color_attribs(color)


def frame_ids(d: Drawing, consumed: set[int]) -> set[int]:
    """Long straight lines along the sheet edges: the drawing frame."""
    out: set[int] = set()
    w, h = d.width, d.height
    if w <= 0 or h <= 0:
        return out
    band_x, band_y = 0.12 * w, 0.12 * h
    for s in d.shapes:
        if s.id in consumed or not s.stroke or s.style.layer is not None:
            continue
        x0, y0, x1, y1 = s.bbox()
        horiz = (y1 - y0) < 0.5 and (x1 - x0) >= 0.5 * w and (y0 <= band_y or y1 >= h - band_y)
        vert = (x1 - x0) < 0.5 and (y1 - y0) >= 0.5 * h and (x0 <= band_x or x1 >= w - band_x)
        rect = (s.closed and (x1 - x0) >= 0.7 * w and (y1 - y0) >= 0.7 * h)
        if horiz or vert or rect:
            out.add(s.id)
    return out


def _center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _span(b) -> float:
    return max(b[2] - b[0], b[3] - b[1])


def roles_in(doc) -> dict[str, str]:
    """Layer name -> role for a DXF written by any profile (description tag, else v1.5 name)."""
    out = dict(LEGACY_NAMES)
    for layer in doc.layers:
        try:
            desc = layer.description or ""
        except Exception:
            desc = ""
        if desc.startswith(ROLE_TAG):
            out[layer.dxf.name] = desc[len(ROLE_TAG):].split()[0]
    return out
