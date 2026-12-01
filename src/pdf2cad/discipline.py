"""Discipline and sheet type, from the title block, the drawing name and the geometry.

Nothing here is keyed to a file name. A page the rules cannot place stays
「其他/未知」 and the converter keeps the v1.4.0 rectify path.

Disciplines: 建筑, 结构, 给排水, 暖通, 电气, 总图, 其他/未知.
Sheet types: 平面图, 立面图, 剖面图, 大样/详图, 设计说明, 材料表/门窗表, 目录, 总平面, 系统图, 其他.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .geom import circumcenter, dist
from .model import COMMON_SCALES, Arc, Drawing, Line

DISCIPLINES = ("建筑", "结构", "给排水", "暖通", "电气", "总图", "其他/未知")
SHEET_TYPES = (
    "平面图", "立面图", "剖面图", "大样/详图", "设计说明",
    "材料表/门窗表", "目录", "总平面", "系统图", "其他",
)
NOTES = {"设计说明", "材料表/门窗表", "目录"}
MEP = {"给排水", "暖通", "电气"}

# Drawing-number prefixes. GS is 结施 (结构) here, SS is 水施 (给排水), matching
# the 建施/结施/水施/暖施/电施 series rather than the other office convention.
_PREFIX = [
    (re.compile(r"建施|(?<![A-Za-z])JS[-_]?\d"), "建筑"),
    (re.compile(r"结施|(?<![A-Za-z])GS[-_]?\d"), "结构"),
    (re.compile(r"水施|(?<![A-Za-z])SS[-_]?\d"), "给排水"),
    (re.compile(r"暖施|(?<![A-Za-z])NS[-_]?\d"), "暖通"),
    (re.compile(r"电施|(?<![A-Za-z])DS[-_]?\d"), "电气"),
    (re.compile(r"总施|(?<![A-Za-z])ZS[-_]?\d"), "总图"),
]
# A- / S- / P- / M- / E- only when the cell is a drawing number, not an axis tag.
_LETTER = [
    (re.compile(r"(?:图号|编号|图纸)\s*[:：]?\s*A[-_]\d{1,4}|(?<![A-Za-z0-9])A[-_]\d{2,4}(?![A-Za-z])"), "建筑"),
    (re.compile(r"(?:图号|编号|图纸)\s*[:：]?\s*S[-_]\d{1,4}|(?<![A-Za-z0-9])S[-_]\d{2,4}(?![A-Za-z])"), "结构"),
    (re.compile(r"(?:图号|编号|图纸)\s*[:：]?\s*P[-_]\d{1,4}|(?<![A-Za-z0-9])P[-_]\d{2,4}(?![A-Za-z])"), "给排水"),
    (re.compile(r"(?:图号|编号|图纸)\s*[:：]?\s*M[-_]\d{1,4}|(?<![A-Za-z0-9])M[-_]\d{2,4}(?![A-Za-z])"), "暖通"),
    (re.compile(r"(?:图号|编号|图纸)\s*[:：]?\s*E[-_]\d{1,4}|(?<![A-Za-z0-9])E[-_]\d{2,4}(?![A-Za-z])"), "电气"),
]

_SCALE = re.compile(r"1\s*[:：]\s*(\d{1,5})")
_ROOM = re.compile(r"客厅|卧室|厨房|卫生间|阳台|电梯|楼梯|门厅|走廊|玄关|书房|餐厅|消防|疏散|防火")
_DOOR = re.compile(r"(?<![A-Za-z])(?:FM|M|C|LC|MC)\s*[甲乙丙丁]?\d{3,4}")
_STRUCT = re.compile(r"(?<![A-Za-z])(?:WKL|KL|KZ|KZL|LL|GZ)\s*\d|(?:配筋|箍筋|HRB|框架梁|框架柱)")
_HVAC = re.compile(r"风管|风口|散流器|风机盘管|空调|新风|回风|送风|暖通")
_ELEC = re.compile(r"配电|灯具|照明|插座|开关|桥架|电缆|电箱")
_PLUMB = re.compile(r"给水|排水|地漏|消火栓|阀门|雨水|(?<![A-Za-z])(?:JL|WL)\d")
_SITE = re.compile(r"总平面|红线|用地|道路中心")

# Ordered so 总平面 and 门窗表 win over the shorter words inside them.
_SHEET_RULES = [
    (re.compile(r"图纸目录|目录"), "目录", 6),
    (re.compile(r"门窗表|门窗统计|材料表"), "材料表/门窗表", 6),
    (re.compile(r"设计说明|施工说明|结构设计说明|建筑设计说明"), "设计说明", 6),
    (re.compile(r"总平面"), "总平面", 6),
    (re.compile(r"系统图|原理图"), "系统图", 5),
    (re.compile(r"大样|详图|节点图"), "大样/详图", 5),
    (re.compile(r"立面"), "立面图", 5),
    (re.compile(r"剖面"), "剖面图", 5),
    (re.compile(r"平面图|平面布置|疏散图|布置图"), "平面图", 5),
]


@dataclass
class Classified:
    discipline: str = "其他/未知"
    sheet_type: str = "其他"
    scale: float | None = None
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    discipline_score: int = 0
    sheet_score: int = 0

    def to_dict(self) -> dict:
        return {
            "discipline": self.discipline,
            "sheet_type": self.sheet_type,
            "scale": self.scale,
            "confidence": round(self.confidence, 3),
            "evidence": list(self.evidence),
        }


@dataclass
class Policy:
    """How rectify should treat this sheet. `legacy` is v1.4.0 unchanged."""

    name: str = "legacy"
    wall_snap: bool | None = None  # None = the v1.4.0 rule (scale >= 20)
    snap_mode: str = "all"  # all | axes | none
    door_logic: bool = False
    per_view: bool = False


def _std_scale(value: float) -> float | None:
    for c in COMMON_SCALES:
        if abs(value - c) < 0.01 * max(c, 1):
            return float(c)
    return None


def scales_in(texts: list[str]) -> list[float]:
    found = []
    for text in texts:
        for m in _SCALE.finditer(text):
            std = _std_scale(float(m.group(1)))
            if std:
                found.append(std)
    return found


def geometry_features(d: Drawing) -> dict:
    """Cheap cues that do not depend on OCR: axis bubbles and door swings."""
    doors = 0
    for s in d.shapes:
        if len(s.segs) == 1 and isinstance(s.segs[0], Arc):
            arc = s.segs[0]
            if 3.0 <= arc.radius <= 22.0 and 55.0 <= abs(arc.sweep) <= 140.0:
                doors += 1
            continue
        if not 3 <= len(s.segs) <= 14 or not all(isinstance(g, Line) for g in s.segs):
            continue
        pts = [s.segs[0].start(), *[g.end() for g in s.segs]]
        span = max(math.dist(pts[0], p) for p in pts)
        if not 4.0 <= span <= 40.0:
            continue
        mid = pts[len(pts) // 2]
        center = circumcenter(pts[0], mid, pts[-1])
        if center is None:
            continue
        radius = dist(center, pts[0])
        if not 3.0 <= radius <= 22.0:
            continue
        if any(abs(dist(center, p) - radius) > 0.22 * radius for p in pts):
            continue
        a0 = math.degrees(math.atan2(pts[0][1] - center[1], pts[0][0] - center[0]))
        a1 = math.degrees(math.atan2(pts[-1][1] - center[1], pts[-1][0] - center[0]))
        sweep = abs((a1 - a0) % 360.0)
        sweep = min(sweep, 360.0 - sweep)
        if 55.0 <= sweep <= 140.0:
            doors += 1
    return {"axis_bubbles": len(d.axis_bubbles), "door_swings": doors}


def classify_strings(texts: list[str], geometry: dict | None = None, *, weight: int = 1) -> Classified:
    """Score one pile of strings. `weight` doubles title-block cells."""
    geo = geometry or {}
    blob = "\n".join(t.strip() for t in texts if t and t.strip())
    disc: dict[str, int] = {k: 0 for k in DISCIPLINES if k != "其他/未知"}
    evidence: list[str] = []

    def add(name: str, pts: int, why: str) -> None:
        disc[name] += pts * weight
        if why not in evidence:
            evidence.append(why)

    for cre, name in _PREFIX + _LETTER:
        m = cre.search(blob)
        if m:
            add(name, 6, f"图号前缀“{m.group(0).strip()}”→{name}")
    if _ROOM.search(blob):
        add("建筑", 2, "图中有房间名或疏散、防火用语")
    doors = len(_DOOR.findall(blob))
    if doors:
        add("建筑", min(3, doors), f"门窗编号 {doors} 处")
    if re.search(r"墙体|剪力墙|砌体", blob):
        add("建筑", 1, "有墙体用语")
    if _STRUCT.search(blob):
        add("结构", 5, "有梁柱编号或配筋用语（KL/KZ 等）")
    if _HVAC.search(blob):
        add("暖通", 4, "有风管、风口或空调用语")
    if _ELEC.search(blob):
        add("电气", 4, "有灯具、开关、插座或配电用语")
    if _PLUMB.search(blob):
        add("给排水", 4, "有给排水、阀门或 JL/WL 用语")
    if _SITE.search(blob):
        add("总图", 4, "有总平面或红线用语")
    if re.search(r"(梁|板|柱|基础|桩)平面", blob):
        add("结构", 5, "图名是梁、板、柱或基础平面")
    # A floor plan, elevation or evacuation drawing names the architectural set.
    # It loses to an explicit structural drawing name scored above.
    if (
        disc["结构"] < 4
        and re.search(r"平面图|疏散图|立面图|剖面图", blob)
        and re.search(r"层|楼|住宅|户型|装修|消防|疏散|门窗", blob)
    ):
        add("建筑", 4, "图名是楼层平面、立面、剖面或疏散图")

    sheet_type, sheet_score, sheet_why = "其他", 0, ""
    for cre, name, pts in _SHEET_RULES:
        m = cre.search(blob)
        if m and pts * weight >= sheet_score:
            sheet_type, sheet_score = name, pts * weight
            sheet_why = f"图名或说明含“{m.group(0)}”→{name}"
    if sheet_type == "总平面":
        add("总图", 3, "图名为总平面")

    # Geometry only fills a gap. It must not outvote a drawing-number prefix.
    text_best = max(disc.values()) if disc else 0
    bubbles = int(geo.get("axis_bubbles") or 0)
    swings = int(geo.get("door_swings") or 0)
    if text_best < 3:
        if swings >= 2:
            add("建筑", 4, f"门扇弧线 {swings} 条")
        elif swings == 1 and bubbles >= 4:
            add("建筑", 2, f"门扇弧线 {swings} 条，轴号 {bubbles} 个")
        if bubbles >= 8 and swings >= 2 and sheet_score < 4:
            sheet_type, sheet_score = "平面图", max(sheet_score, 3)
            sheet_why = sheet_why or f"轴号 {bubbles} 个且有门扇，按平面图"
        if bubbles >= 8 and sheet_type == "其他":
            sheet_type, sheet_score = "平面图", 2
            sheet_why = f"轴号 {bubbles} 个，图面像平面"
    if sheet_why and sheet_why not in evidence:
        evidence.append(sheet_why)

    scales = scales_in(texts)
    scale = scales[0] if scales else None
    if scale and scale <= 20 and sheet_type in ("其他", "平面图") and re.search(r"大样|详图|索引", blob):
        sheet_type, sheet_score = "大样/详图", max(sheet_score, 5)
        evidence.append(f"比例 1:{scale:g} 且有大样或索引符号")
    elif scale and scale <= 10 and swings == 0 and bubbles < 4 and sheet_type == "其他":
        # A large scale on its own is not enough: a 1:2 plate is not a 大样.
        pass
    if scale:
        evidence.append(f"比例文字 1:{scale:g}")

    best_name, best_pts = "其他/未知", 0
    if disc:
        best_name, best_pts = max(disc.items(), key=lambda kv: kv[1])
        if best_pts <= 0:
            best_name = "其他/未知"
    # Confidence is deliberately harsh: a single room name must not leave the legacy path.
    confidence = min(0.95, 0.18 + 0.09 * best_pts + 0.07 * sheet_score)
    if best_pts <= 0 and sheet_score <= 0:
        confidence = 0.0
    return Classified(
        discipline=best_name,
        sheet_type=sheet_type,
        scale=scale,
        confidence=confidence,
        evidence=evidence,
        discipline_score=best_pts,
        sheet_score=sheet_score,
    )


def merge_classification(primary: Classified, extra: Classified) -> Classified:
    """Title-block result wins ties; view text can still raise a sheet type."""
    if extra.discipline_score > primary.discipline_score + 1 and extra.discipline != "其他/未知":
        discipline, dscore = extra.discipline, extra.discipline_score
    else:
        discipline, dscore = primary.discipline, primary.discipline_score
    if extra.sheet_score > primary.sheet_score:
        sheet, sscore = extra.sheet_type, extra.sheet_score
    else:
        sheet, sscore = primary.sheet_type, primary.sheet_score
    scale = primary.scale or extra.scale
    evidence = list(dict.fromkeys([*primary.evidence, *extra.evidence]))
    confidence = min(0.95, 0.18 + 0.09 * dscore + 0.07 * sscore)
    return Classified(discipline, sheet, scale, confidence, evidence, dscore, sscore)


def policy_for(c: Classified) -> Policy:
    """Type-specific rectify. Unknown stays on the v1.4.0 path."""
    if c.sheet_type in NOTES and c.sheet_score >= 4:
        return Policy("notes", wall_snap=False, snap_mode="none", door_logic=False, per_view=False)
    # A named detail keeps its own view scale even when the discipline is only a hint.
    if c.sheet_type == "大样/详图" and c.sheet_score >= 5:
        arch = c.discipline == "建筑" and c.discipline_score >= 3
        return Policy("detail", wall_snap=arch, snap_mode="all", door_logic=arch, per_view=True)
    if c.confidence < 0.55 or c.discipline == "其他/未知" or c.discipline_score < 3:
        return Policy("legacy")
    if c.sheet_type == "大样/详图":
        return Policy(
            "detail",
            wall_snap=c.discipline == "建筑",
            snap_mode="all",
            door_logic=c.discipline == "建筑",
            per_view=True,
        )
    if c.discipline == "建筑" and c.sheet_type == "平面图":
        return Policy("arch-plan", wall_snap=True, snap_mode="all", door_logic=True, per_view=True)
    if c.discipline == "建筑":
        return Policy("arch", wall_snap=False, snap_mode="all", door_logic=False, per_view=True)
    if c.discipline == "结构":
        return Policy("structure", wall_snap=False, snap_mode="all", door_logic=False, per_view=True)
    if c.discipline in MEP:
        return Policy("mep", wall_snap=False, snap_mode="axes", door_logic=False, per_view=True)
    if c.discipline == "总图":
        return Policy("site", wall_snap=False, snap_mode="all", door_logic=False, per_view=True)
    return Policy("legacy")


def ocr_clip_strings(page, clip) -> list[str]:
    """OCR one paper-space crop. Missing RapidOCR, or a failed read, yields nothing."""
    try:
        from . import ocrtext
        if not ocrtext.available():
            return []
        import numpy as np
        import pymupdf
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False)
        if pix.width < 8 or pix.height < 8:
            return []
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        eng = ocrtext._get_engine()
        res, _ = eng(arr)
    except Exception:
        return []
    out = []
    for item in res or []:
        if len(item) < 3:
            continue
        text, score = str(item[1]).strip(), float(item[2])
        if score >= 0.45 and text:
            out.append(text)
    return out


def paper_bbox_to_clip(page, bbox):
    """Paper millimetres, y up, to a clip in the displayed page (y down)."""
    import pymupdf
    pt = 72 / 25.4
    x0, y0, x1, y1 = bbox
    h = page.rect.height
    py0 = h - y1 * pt
    py1 = h - y0 * pt
    return pymupdf.Rect(x0 * pt, min(py0, py1), x1 * pt, max(py0, py1))
