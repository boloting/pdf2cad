"""Command line: pdf2cad drawing.pdf [-o drawing.dxf] [--scale 100] [--all-pages]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pymupdf

from .convert import Options, convert_page
from .layers import PROFILES, load_overrides


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="pdf2cad",
        description="把矢量 PDF 图纸转换成 DXF，并还原标注、图块、填充和文字。",
    )
    p.add_argument("pdf", type=Path, help="输入的矢量 PDF 文件")
    p.add_argument("-o", "--output", type=Path, help="输出 DXF 路径（默认与 PDF 同名）")
    p.add_argument("-p", "--page", type=int, default=1, help="要转换的页码，从 1 开始（默认 1）")
    p.add_argument("--all-pages", action="store_true", help="转换所有页，每页一个 DXF")
    p.add_argument("-s", "--scale", type=float, help="比例：1 图纸毫米等于多少模型单位，如 1:100 填 100。不填则按标注自动识别")
    p.add_argument("--no-dims", action="store_true", help="不识别标注")
    p.add_argument("--no-hatch", action="store_true", help="不识别填充")
    p.add_argument("--no-blocks", action="store_true", help="不识别图块")
    p.add_argument("--no-ocr", action="store_true", help="不用文字识别还原转曲文字")
    p.add_argument("--ocr", action="store_true", help="即使 PDF 里有文字对象，也对转曲文字做识别")
    p.add_argument("--text-height-factor", type=float, default=0.7, help="字高 = PDF 字号 × 该系数（默认 0.7）")
    p.add_argument(
        "--layers", choices=PROFILES, default="standard",
        help="图层命名：standard = 按专业和角色分层（建-剖切线、建-标高、电-线路…，默认）；"
             "legacy = 旧版按颜色和线宽命名（PDF_000000_0.15…）",
    )
    p.add_argument(
        "--layer-map", type=Path,
        help="图层映射 JSON，改默认层名、颜色或是否打印，如 {\"建-剖切线\": \"建-墙体\"}",
    )
    p.add_argument("--json", action="store_true", help="以 JSON 输出识别报告")
    args = p.parse_args(argv)
    try:
        layer_map = load_overrides(args.layer_map)
    except (OSError, ValueError) as e:
        print(f"图层映射文件有误: {e}", file=sys.stderr)
        return 2

    if not args.pdf.exists():
        print(f"找不到文件: {args.pdf}", file=sys.stderr)
        return 2
    try:
        doc = pymupdf.open(args.pdf)
    except Exception as e:  # noqa: BLE001
        print(f"无法打开 PDF: {e}", file=sys.stderr)
        return 2

    pages = range(doc.page_count) if args.all_pages else [args.page - 1]
    reports = []
    with doc:
        for i in pages:
            opts = Options(
                page=i, scale=args.scale, dimensions=not args.no_dims, hatches=not args.no_hatch,
                blocks=not args.no_blocks, text_height_factor=args.text_height_factor,
                ocr=False if args.no_ocr else (True if args.ocr else "auto"),
                layer_profile=args.layers, layer_map=layer_map,
            )
            try:
                result = convert_page(doc, opts)
            except ValueError as e:
                print(str(e), file=sys.stderr)
                return 2
            out = args.output or args.pdf.with_suffix(".dxf")
            if args.all_pages and doc.page_count > 1:
                out = out.with_name(f"{out.stem}_p{i + 1}{out.suffix}")
            rep = result.report.to_dict()
            rep["output"] = str(out)
            reports.append(rep)
            if rep.get("page_check", {}).get("refuse"):
                for w in rep["warnings"]:
                    print(w, file=sys.stderr)
                print(f"已拒绝转换第 {i + 1} 页（{rep['page_check']['category']}）。", file=sys.stderr)
                if args.json:
                    print(json.dumps(reports if args.all_pages else reports[0], ensure_ascii=False, indent=2))
                return 2
            out.write_bytes(result.dxf_bytes())
            if not args.json:
                _print_report(rep)

    if args.json:
        print(json.dumps(reports if args.all_pages else reports[0], ensure_ascii=False, indent=2))
    return 0


def _print_report(rep: dict) -> None:
    src = {"dimensions": "按标注识别", "manual": "手动指定", "default": "未识别，按 1:1"}[rep["scale_source"]]
    print(f"第 {rep['page'] + 1}/{rep['page_count']} 页 -> {rep['output']}")
    print(f"  比例 1:{rep['scale']:g}（{src}），图层 {len(rep['layers'])} 个")
    found = [f"{k} {v}" for k, v in rep["recognized"].items() if v]
    print("  识别: " + ("，".join(found) if found else "无"))
    pc = rep.get("page_check") or {}
    if pc:
        c = pc.get("counts") or {}
        print(
            f"  页面 {pc.get('category')}：矢量 {c.get('usable_items', 0)}，"
            f"文字 {c.get('text_chars', 0)}，图片 {c.get('images', 0)}"
        )
    sh = rep.get("sheet") or {}
    if sh:
        print(
            f"  专业 {sh.get('discipline')}，图别 {sh.get('sheet_type')}，"
            f"置信度 {float(sh.get('confidence') or 0):.0%}，规则 {sh.get('policy', '')}"
        )
    for v in rep.get("views") or []:
        sc = v.get("scale")
        print(
            f"  视图{v.get('index')} {v.get('title') or '（无图名）'}："
            f"{v.get('discipline')} {v.get('sheet_type')}"
            + (f" 1:{sc:g}" if isinstance(sc, (int, float)) and sc else "")
        )
    if rep.get("provenance"):
        print(f"  来源: {rep['provenance']}")
    for loss in rep.get("conversion_loss") or []:
        print(f"  转换损失: {loss}")
    for w in rep["warnings"]:
        print(f"  注意: {w}")


if __name__ == "__main__":
    raise SystemExit(main())
