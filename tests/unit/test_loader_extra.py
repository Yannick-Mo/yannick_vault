"""loader 扩展测试：docx 顺序与 PDF 扫描件提示。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pytest

from config import Config
from core.loader import load_document


def _cfg():
    return Config()


def _make_docx() -> Path:
    import docx

    doc = docx.Document()
    doc.add_heading("标题一", level=1)
    doc.add_paragraph("第一段正文。")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "a"
    table.cell(0, 1).text = "b"
    table.cell(1, 0).text = "c"
    table.cell(1, 1).text = "d"
    doc.add_paragraph("第二段正文。")
    p = Path(__file__).parent / "_tmp_docx_order.docx"
    doc.save(p)
    return p


def _make_blank_pdf() -> Path:
    import fitz

    doc = fitz.open()
    doc.new_page(width=595, height=842)
    p = Path(__file__).parent / "_tmp_blank.pdf"
    doc.save(p)
    doc.close()
    return p


def test_docx_preserves_order():
    p = _make_docx()
    try:
        blocks = load_document(p, _cfg())
        kinds = [b.kind for b in blocks]
        assert kinds[:4] == ["heading", "paragraph", "table", "paragraph"], kinds
    finally:
        p.unlink(missing_ok=True)


def test_scanned_pdf_error_hint():
    p = _make_blank_pdf()
    try:
        with pytest.raises(ValueError) as ei:
            load_document(p, _cfg())
        msg = str(ei.value)
        assert ("扫描" in msg) or ("OCR" in msg), msg
    finally:
        p.unlink(missing_ok=True)


def test_xlsx_loads_with_meta():
    import openpyxl

    p = Path(__file__).parent / "_tmp_table.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "数据"
    ws.append(["名称", "数值"])
    ws.append(["A", 1])
    wb.save(p)
    try:
        blocks = load_document(p, _cfg())
        assert blocks, "应解析出表格内容"
        assert any(b.kind == "table" for b in blocks)
        assert any(b.meta.get("sheet") == "数据" for b in blocks)
    finally:
        p.unlink(missing_ok=True)


def test_gbk_txt_decodes():
    p = Path(__file__).parent / "_tmp_gbk.txt"
    p.write_bytes("中文内容：混合检索测试。\n第二行。".encode("gbk"))
    try:
        blocks = load_document(p, _cfg())
        assert blocks
        assert "混合检索" in blocks[0].text
    finally:
        p.unlink(missing_ok=True)


def test_pptx_group_shapes_extracted():
    from pptx import Presentation
    from pptx.util import Inches

    p = Path(__file__).parent / "_tmp_group.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # 空白版式
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "顶层文本"
    group = slide.shapes.add_group_shape()
    inner = group.shapes.add_textbox(Inches(0), Inches(0), Inches(3), Inches(1))
    inner.text_frame.text = "组内文本"
    prs.save(p)
    try:
        blocks = load_document(p, _cfg())
        text = "\n".join(b.text for b in blocks)
        assert "顶层文本" in text
        assert "组内文本" in text, "应提取组形状内的文本框"
    finally:
        p.unlink(missing_ok=True)
