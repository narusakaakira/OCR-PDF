from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree

from src.builders.math_converter import latex_to_omml
from src.models.ast_schema import BlockType, ContentBlock, DocumentAST, InlineSpan

_OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for border_name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = OxmlElement(f"w:{border_name}")
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), "4")
        edge.set(qn("w:space"), "0")
        edge.set(qn("w:color"), "888888")
        borders.append(edge)
    tbl_pr.append(borders)


def _parse_html_table(html: str) -> Tuple[int, int, List[List[Tuple[int, int, Tag, int, int]]]]:
    """
    Parse an HTML table into a grid of (row_idx, col_idx, cell_tag, rowspan, colspan) entries,
    dropping completely empty ghost rows when non-empty rows exist.
    """
    soup = BeautifulSoup(html, "lxml")
    tr_tags = soup.find_all("tr")
    if not tr_tags:
        return 0, 0, []

    def _cell_has_content(cell: Tag) -> bool:
        if cell.get_text(strip=True):
            return True
        return any(bool(t.get("data-latex", "").strip()) for t in cell.find_all(attrs={"data-latex": True}))

    # Filter out rows where every cell is empty and no cell has rowspan > 1
    non_empty_trs = [
        tr
        for tr in tr_tags
        if any(
            _cell_has_content(c) or int(c.get("rowspan", 1) or 1) > 1
            for c in tr.find_all(["td", "th"])
        )
    ]
    if non_empty_trs:
        tr_tags = non_empty_trs

    occupied = set()
    rows_cells: List[List[Tuple[int, int, Tag, int, int]]] = []
    max_cols = 0

    for r_idx, tr in enumerate(tr_tags):
        row_items: List[Tuple[int, int, Tag, int, int]] = []
        c_idx = 0
        for cell in tr.find_all(["td", "th"]):
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            rowspan = max(1, int(cell.get("rowspan", 1) or 1))
            colspan = max(1, int(cell.get("colspan", 1) or 1))

            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied.add((r_idx + dr, c_idx + dc))

            row_items.append((r_idx, c_idx, cell, rowspan, colspan))
            c_idx += colspan
            max_cols = max(max_cols, c_idx)
        rows_cells.append(row_items)

    return len(tr_tags), max_cols, rows_cells


class DocxBuilder:
    def __init__(self, default_font: str = "Times New Roman", font_size_pt: int = 12) -> None:
        self.default_font = default_font
        self.font_size_pt = font_size_pt

    def build(self, doc_ast: DocumentAST, output_path: str | Path) -> Path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        doc = Document()
        self._configure_styles(doc)

        for page_idx, page in enumerate(doc_ast.pages):
            for block in page.blocks:
                self._write_block(doc, block)
            if page_idx < len(doc_ast.pages) - 1:
                doc.add_page_break()

        doc.save(str(out_path))
        return out_path

    def _configure_styles(self, doc: Document) -> None:
        normal = doc.styles["Normal"]
        normal.font.name = self.default_font
        normal.font.size = Pt(self.font_size_pt)
        r_pr = normal.element.get_or_add_rPr()
        r_fonts = r_pr.rFonts
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.append(r_fonts)
        r_fonts.set(qn("w:eastAsia"), self.default_font)

        for section in doc.sections:
            section.top_margin = Inches(0.8)
            section.bottom_margin = Inches(0.8)
            section.left_margin = Inches(0.9)
            section.right_margin = Inches(0.8)

    def _write_block(self, doc: Document, block: ContentBlock) -> None:
        if block.block_type == BlockType.HEADING:
            level = min(max(block.heading_level or 2, 1), 4)
            p = doc.add_heading(level=level)
            self._append_spans(p, block.spans)

        elif block.block_type == BlockType.PARAGRAPH:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            self._append_spans(p, block.spans)

        elif block.block_type == BlockType.CAPTION:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(6)
            self._append_spans(p, block.spans, force_italic=True)

        elif block.block_type == BlockType.FORMULA_BLOCK:
            self._write_formula_block(doc, block)

        elif block.block_type == BlockType.TABLE:
            self._write_table_block(doc, block)

        elif block.block_type == BlockType.FIGURE:
            self._write_image_block(doc, block)

    def _append_spans(self, paragraph, spans: List[InlineSpan], force_italic: bool = False) -> None:
        for span in spans:
            if span.is_formula and span.latex:
                omml = latex_to_omml(span.latex, display=False)
                if omml is not None:
                    self._append_omml_to_paragraph(paragraph, omml)
                    continue
                fallback = span.fallback_text or span.latex
                run = paragraph.add_run(fallback)
                run.italic = True if span.fallback_text else True
            else:
                run = paragraph.add_run(span.text)
                run.bold = span.bold
                run.italic = span.italic or force_italic

    def _write_formula_block(self, doc: Document, block: ContentBlock) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)

        omml = latex_to_omml(block.latex, display=True) if block.latex else None
        if block.equation_number:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.tab_stops.add_tab_stop(Inches(3.4), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(6.8), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            if omml is not None:
                self._append_omml_to_paragraph(p, omml)
            elif block.image_bytes:
                run = p.add_run()
                x1, _, x2, _ = block.bbox
                est_w = max(1.0, min(5.4, (x2 - x1) / 250.0)) if x2 > x1 else 3.0
                run.add_picture(io.BytesIO(block.image_bytes), width=Inches(est_w))
            elif block.latex:
                run = p.add_run(block.latex)
                run.italic = True
            p.add_run(f"\t{block.equation_number}")
            return

        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if omml is not None:
            o_math_para = etree.Element(f"{{{_OMML_NS}}}oMathPara")
            o_math_para.append(omml)
            p._p.append(o_math_para)
            return

        if block.image_bytes:
            run = p.add_run()
            x1, _, x2, _ = block.bbox
            est_w = max(1.0, min(5.8, (x2 - x1) / 250.0)) if x2 > x1 else 3.0
            run.add_picture(io.BytesIO(block.image_bytes), width=Inches(est_w))
        elif block.latex:
            run = p.add_run(f"$${block.latex}$$")
            run.italic = True

    def _populate_rich_cell(self, word_cell, html_cell: Tag) -> None:
        word_cell.text = ""
        p = word_cell.paragraphs[0]

        def _walk(node) -> None:
            for child in node.children:
                if isinstance(child, NavigableString):
                    txt = str(child)
                    if txt:
                        p.add_run(txt)
                elif isinstance(child, Tag):
                    latex = child.get("data-latex")
                    if latex:
                        ltx_str = str(latex).strip()
                        omml = latex_to_omml(ltx_str, display=False)
                        if omml is not None:
                            self._append_omml_to_paragraph(p, omml)
                        elif ltx_str:
                            r = p.add_run(ltx_str)
                            r.italic = True
                    elif child.name == "sub":
                        sub_txt = child.get_text()
                        if sub_txt:
                            r = p.add_run(sub_txt)
                            r.font.subscript = True
                    elif child.name == "sup":
                        sup_txt = child.get_text()
                        if sup_txt:
                            r = p.add_run(sup_txt)
                            r.font.superscript = True
                    elif child.name in ("b", "strong"):
                        b_txt = child.get_text()
                        if b_txt:
                            r = p.add_run(b_txt)
                            r.bold = True
                    elif child.name in ("i", "em"):
                        i_txt = child.get_text()
                        if i_txt:
                            r = p.add_run(i_txt)
                            r.italic = True
                    elif child.name == "br":
                        p.add_run("\n")
                    else:
                        _walk(child)

        _walk(html_cell)

    def _write_table_block(self, doc: Document, block: ContentBlock) -> None:
        if block.html_table:
            num_rows, num_cols, row_items = _parse_html_table(block.html_table)
            if num_rows > 0 and num_cols > 0:
                table = doc.add_table(rows=num_rows, cols=num_cols)
                table.autofit = True
                _set_table_borders(table)
                for items in row_items:
                    for r_idx, c_idx, cell_tag, rowspan, colspan in items:
                        cell = table.cell(r_idx, c_idx)
                        if rowspan > 1 or colspan > 1:
                            end_r = min(r_idx + rowspan - 1, num_rows - 1)
                            end_c = min(c_idx + colspan - 1, num_cols - 1)
                            cell = cell.merge(table.cell(end_r, end_c))
                        self._populate_rich_cell(cell, cell_tag)
                doc.add_paragraph()
                return

        # Fallback to table image if HTML parsing failed
        self._write_image_block(doc, block)

    def _write_image_block(self, doc: Document, block: ContentBlock) -> None:
        if not block.image_bytes:
            return
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        # Scale reasonably within printable page width (~6.3 inches)
        x1, _, x2, _ = block.bbox
        est_width_in = max(1.5, min(6.2, (x2 - x1) / 300.0))
        run.add_picture(io.BytesIO(block.image_bytes), width=Inches(est_width_in))

    @staticmethod
    def _append_omml_to_paragraph(paragraph, omml: etree._Element) -> None:
        # Ensure we append an <m:oMath> element
        tag_local = etree.QName(omml).localname
        if tag_local == "oMathPara":
            inner = omml.find(f"{{{_OMML_NS}}}oMath")
            if inner is not None:
                paragraph._p.append(inner)
                return
        paragraph._p.append(omml)
