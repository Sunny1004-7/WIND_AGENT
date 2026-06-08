"""
Word 组装：正文宋体小四、黑色；“2.4 / 2.5 / 2.6”节级标题为四号加粗；
其余小节标题与正文为小四、不加粗；表格单元格水平/垂直居中；图题与表题居中。
威布尔概率密度以居中「公式体」文字（Cambria Math + 上标）呈现，避免 OMML 在部分环境下显示不全。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from docx.oxml.ns import qn

def _style_run(run, size_pt: float = 12.0):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = False
    run.italic = False


def _para(
    doc: Document,
    text: str,
    *,
    center: bool = False,
    first_line_indent_pt: float | None = 24.0,
    space_after_pt: float = 3.0,
):
    """正文段落：首行左缩进 24 pt（约 2 字符）；双换行拆成多段，每段单独缩进。"""
    raw = (text or "").replace("\r\n", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    if not blocks:
        blocks = [raw.strip()] if raw.strip() else []
    if not blocks:
        return None
    last_p = None
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        merged = "".join(lines) if lines else block
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(space_after_pt)
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif first_line_indent_pt is not None:
            p.paragraph_format.first_line_indent = Pt(first_line_indent_pt)
        r = p.add_run(merged)
        _style_run(r)
        last_p = p
    return last_p


def _heading(doc: Document, text: str, *, first_indent: float = 0.0, space_before: float = 6.0):
    """小节标题：宋体小四顶格（无首行缩进），不加粗。"""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.first_line_indent = Pt(0)
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(first_indent)
    r = p.add_run(text)
    _style_run(r)
    return p


def _heading_major_section(doc: Document, text: str, *, space_before: float = 10.0):
    """章内节标题（如 2.4、2.5、2.6）：四号、加粗、顶格。"""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0, 0, 0)
    r.bold = True
    r.italic = False
    return p


def _math_text_run(paragraph, text: str, *, size_pt: float = 11.0, superscript: bool = False):
    r = paragraph.add_run(text)
    r.font.name = "Cambria Math"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
    r.font.size = Pt(size_pt)
    r.font.color.rgb = RGBColor(0, 0, 0)
    r.font.bold = False
    r.font.italic = False
    if superscript:
        r.font.superscript = True


def _add_weibull_pdf_text_equation(doc: Document):
    """
    威布尔风速概率密度（floc=0）常用形式，用公式体文字排印，避免 OMML 空框：
    f(V) = (k/A)·(V/A)^(k−1)·exp(−(V/A)^k)
    """
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.first_line_indent = Pt(0)
    _math_text_run(p, "f(V) = (k/A)·(V/A)")
    _math_text_run(p, "k−1", superscript=True)
    _math_text_run(p, "·exp(−(V/A)")
    _math_text_run(p, "k", superscript=True)
    _math_text_run(p, ")")


def _set_document_default(doc: Document):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    st.font.size = Pt(12)
    try:
        st.font.color.rgb = RGBColor(0, 0, 0)
    except Exception:
        pass


def _df_to_table(doc: Document, df: pd.DataFrame, caption: str | None = None):
    if caption:
        _para(doc, caption, center=True, first_line_indent_pt=None, space_after_pt=6)
    if df is None or df.empty:
        _para(doc, "（无表数据）")
        return
    t = doc.add_table(rows=1 + len(df), cols=len(df.columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for j, col in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.text = str(col)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                _style_run(r)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if pd.isna(v):
                txt = "—"
            elif isinstance(v, float):
                txt = f"{v:.4f}".rstrip("0").rstrip(".")
            elif isinstance(v, (int, np.integer)):
                txt = str(int(v))
            else:
                txt = str(v)
            cell.text = txt
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    _style_run(r)
    doc.add_paragraph().paragraph_format.space_after = Pt(10)


def _fig(doc: Document, path: Path | None, caption: str, width_cm: float = 14.0, missing_note: str | None = None):
    if path is None or not path.exists():
        _para(doc, missing_note or f"【{caption}】因数据或资料不足未生成图件。", first_line_indent_pt=24.0)
        doc.add_paragraph().paragraph_format.space_after = Pt(10)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run()
    r.add_picture(str(path), width=Cm(width_cm))
    _style_run(r)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(5)
    cap.paragraph_format.first_line_indent = Pt(0)
    rr = cap.add_run(caption)
    _style_run(rr)


def build_document(out_path: Path, bundle: dict[str, Any]) -> Path:
    doc = Document()
    _set_document_default(doc)
    sect = doc.sections[0]
    sect.top_margin = Cm(2.54)
    sect.bottom_margin = Cm(2.54)
    sect.left_margin = Cm(3.17)
    sect.right_margin = Cm(3.17)

    _para(
        doc,
        "风电场工程可行性研究（节选）\n第2章 风能资源 · 2.4～2.6 节（EEE2104 测风塔 2022 年整编）",
        center=True,
        first_line_indent_pt=None,
        space_after_pt=8,
    )

    std = bundle.get("standards_text", "")
    _heading(doc, "编制依据（摘录）")
    for line in std.split("\n"):
        if line.strip():
            _para(doc, line.strip())

    doc.add_page_break()

    # —— 2.4 ——
    _heading_major_section(doc, "2.4 风电场测风塔及测风资料分析")
    for t in bundle.get("sec24_intro", []):
        _para(doc, t)

    _heading(doc, "2.4.1 风电场测风设备及位置概况")
    for t in bundle.get("sec241_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_241"), "表 2.4-1  测风塔情况统计")
    _fig(
        doc,
        bundle.get("fig_241_path"),
        "图 2.4-1  测风塔与风电场机位相对位置示意图",
        width_cm=12,
        missing_note="图 2.4-1：本 Demo 仅具备测风塔 Excel 数据，未提供风电场机位坐标及地理接线资料，无法绘制与示例报告一致的相对位置示意图。",
    )

    _heading(doc, "2.4.2 测风数据检验与处理")
    _heading(doc, "2.4.2.1  完整性合理性检验", first_indent=0.0)
    for t in bundle.get("sec2421_rules", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_242_gap"), "表 2.4-2  测风塔缺测数据统计表")

    _heading(doc, "2.4.2.2  缺测及不合理测风数据的处理", first_indent=0.0)
    for t in bundle.get("sec2422_body", []):
        _para(doc, t)

    _heading(doc, "2.4.2.3  测风塔代表性", first_indent=0.0)
    for t in bundle.get("sec2423_body", []):
        _para(doc, t)

    doc.add_page_break()

    # —— 2.5 ——
    _heading_major_section(doc, "2.5 测风塔风况分析")
    for t in bundle.get("sec25_intro", []):
        _para(doc, t)

    _heading(doc, "2.5.1  平均风速和风功率密度")
    for t in bundle.get("sec251_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_251"), "表 2.5-1  测风塔不同高度平均风速、风功率密度统计表")

    _heading(doc, "2.5.2  湍流强度")
    for t in bundle.get("sec252_formula", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_252"), "表 2.5-2  测风塔不同高度湍流计算成果表")
    for t in bundle.get("sec252_interp", []):
        _para(doc, t)

    _heading(doc, "2.5.3  风切变")
    for t in bundle.get("sec253_formula", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_253"), "表 2.5-3  测风塔风切变指数计算成果表")
    for t in bundle.get("sec253_interp", []):
        _para(doc, t)
    _fig(doc, bundle.get("fig_253_profile"), "图 2.5-1  年平均风速随高度变化", width_cm=10.5)

    _heading(doc, "2.5.4  空气密度")
    for t in bundle.get("sec254_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_254"), "表 2.5-4  空气密度计算成果")

    _heading(doc, "2.5.5  测风塔代表年分析及订正")
    _heading(doc, "2.5.5.1  长期系列的分析", first_indent=0.0)
    for t in bundle.get("sec2551_body", []):
        _para(doc, t)
    _heading(doc, "2.5.5.2  测风数据的分析", first_indent=0.0)
    for t in bundle.get("sec2552_body", []):
        _para(doc, t)
    _heading(doc, "2.5.5.3  测风数据的订正", first_indent=0.0)
    for t in bundle.get("sec2553_body", []):
        _para(doc, t)

    doc.add_page_break()

    # —— 2.6 ——
    _heading_major_section(doc, "2.6 测风塔风能资源分析")
    for t in bundle.get("sec26_intro", []):
        _para(doc, t)

    _heading(doc, "2.6.1  风向频率和风能密度方向分布")
    for t in bundle.get("sec261_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_261"), "表 2.6-1  测风塔风向风能频率统计成果表（节选）")

    for cap, pth, w in bundle.get("figs_261", []):
        _fig(doc, pth, cap, width_cm=w)
    for t in bundle.get("sec261_after_figs", []):
        _para(doc, t)

    _heading(doc, "2.6.2  代表年风速、风功率密度年内变化")
    for t in bundle.get("sec262_note", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_262_v"), "表 2.6-2  各高度月平均风速成果")
    _df_to_table(doc, bundle.get("table_262_g"), "表 2.6-3  各高度月平均风功率密度成果")
    for cap, pth, w in bundle.get("figs_262", []):
        _fig(doc, pth, cap, width_cm=w)
    for t in bundle.get("sec262_after_figs", []):
        _para(doc, t)

    _heading(doc, "2.6.3  风速和风功率密度日内变化")
    for t in bundle.get("sec263_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_263"), "表 2.6-4  各高度风速与风功率密度日变化成果（节选）")
    for cap, pth, w in bundle.get("figs_263", []):
        _fig(doc, pth, cap, width_cm=w)
    for t in bundle.get("sec263_after_figs", []):
        _para(doc, t)

    _heading(doc, "2.6.4  风速和风能频率分布")
    for t in bundle.get("sec264_body", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_264_eff"), "表 2.6-5  有效风速段（3～25 m/s）统计")
    _df_to_table(doc, bundle.get("table_264_bins"), "表 2.6-6  风速与风能频率分布")
    for cap, pth, w in bundle.get("figs_264", []):
        _fig(doc, pth, cap, width_cm=w)
    for t in bundle.get("sec264_after_figs", []):
        _para(doc, t)

    _heading(doc, "2.6.5  风频曲线及威布尔参数")
    for t in bundle.get("sec265_formula_intro", []):
        _para(doc, t)
    _add_weibull_pdf_text_equation(doc)
    for t in bundle.get("sec265_formula_after", []):
        _para(doc, t)
    _df_to_table(doc, bundle.get("table_265"), "表 2.6-7  威布尔参数统计表")
    for cap, pth, w in bundle.get("figs_265", []):
        _fig(doc, pth, cap, width_cm=w)
    for t in bundle.get("sec265_after_figs", []):
        _para(doc, t)

    for t in bundle.get("closing", []):
        _para(doc, t)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path
