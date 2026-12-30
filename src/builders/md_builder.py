from __future__ import annotations

from pathlib import Path
import re
from typing import List

from bs4 import BeautifulSoup, NavigableString, Tag

from src.models.ast_schema import BlockType, ContentBlock, DocumentAST, InlineSpan

_LEADING_MD_HEADING_RE = re.compile(r"^(\s*)(#{1,6})(\s|$)")


def _cell_to_markdown(cell: Tag) -> str:
    parts: List[str] = []
    for node in cell.children:
        if isinstance(node, NavigableString):
            parts.append(str(node))
        elif isinstance(node, Tag):
            latex = node.get("data-latex")
            if latex:
                safe_ltx = str(latex).strip().replace("|", r"\vert ")
                parts.append(f"${safe_ltx}$")
            elif node.name == "sub":
                sub_t = node.get_text(strip=True)
                parts.append(f"<sub>{sub_t}</sub>" if sub_t else "")
            elif node.name == "sup":
                sup_t = node.get_text(strip=True)
                parts.append(f"<sup>{sup_t}</sup>" if sup_t else "")
            elif node.name == "br":
                parts.append(" ")
            else:
                parts.append(_cell_to_markdown(node))
    raw = " ".join("".join(parts).split())
    # Escape any non-math pipe outside $...$
    out: List[str] = []
    in_math = False
    for ch in raw:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif ch == "|" and not in_math:
            out.append("\\|")
        else:
            out.append(ch)
    return "".join(out)


def _html_table_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    rows = soup.find_all("tr")
    if not rows:
        return ""

    md_rows: List[List[str]] = []
    max_cols = 0
    for tr in rows:
        cells = tr.find_all(["th", "td"])
        row_vals: List[str] = []
        for cell in cells:
            txt = _cell_to_markdown(cell)
            colspan = max(1, int(cell.get("colspan", 1) or 1))
            row_vals.append(txt)
            for _ in range(colspan - 1):
                row_vals.append("")
        max_cols = max(max_cols, len(row_vals))
        md_rows.append(row_vals)

    # Drop completely empty ghost rows when table has real content rows
    non_empty_rows = [r for r in md_rows if any(c.strip() for c in r)]
    if non_empty_rows:
        md_rows = non_empty_rows

    if max_cols == 0 or not md_rows:
        return ""

    lines: List[str] = []
    for idx, row in enumerate(md_rows):
        padded = row + [""] * (max_cols - len(row))
        lines.append("| " + " | ".join(padded) + " |")
        if idx == 0:
            lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    return "\n".join(lines)


def _wrap_styled_line(seg: str, bold: bool, italic: bool) -> str:
    if not seg or (not bold and not italic):
        return seg
    stripped = seg.strip(" \t")
    if not stripped:
        return seg
    start_idx = seg.find(stripped)
    lead = seg[:start_idx]
    trail = seg[start_idx + len(stripped) :]
    marker = "***" if (bold and italic) else ("**" if bold else "*")
    return f"{lead}{marker}{stripped}{marker}{trail}"


def _spans_to_markdown(spans: List[InlineSpan], is_heading: bool = False) -> str:
    parts: List[str] = []
    for span in spans:
        if span.is_formula and span.latex:
            ltx = span.latex.strip()
            parts.append(f" ${ltx}$ " if ltx else "")
        elif is_heading:
            # Headings already carry bold styling; only preserve italic if needed
            parts.append(_wrap_styled_line(span.text, bold=False, italic=span.italic and not span.bold))
        else:
            lines = span.text.split("\n")
            wrapped_lines = [_wrap_styled_line(ln, span.bold, span.italic) for ln in lines]
            parts.append("\n".join(wrapped_lines))
    joined = "".join(parts)
    cleaned_lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in joined.split("\n")]
    return "\n".join(ln for ln in cleaned_lines if ln)


def _escape_paragraph_lines(txt: str) -> str:
    out_lines: List[str] = []
    for ln in txt.split("\n"):
        # Prevent normal paragraph lines starting with '#' from hijacking Markdown Outline H1..H6
        ln = _LEADING_MD_HEADING_RE.sub(r"\1\\\2\3", ln)
        out_lines.append(ln)
    # Use Markdown hard line break (two trailing spaces + \n) when block intentionally contains multiple lines (e.g. TOC)
    if len(out_lines) > 1:
        return "  \n".join(out_lines)
    return out_lines[0] if out_lines else ""


class MdBuilder:
    def build(self, doc_ast: DocumentAST, output_md_path: str | Path) -> Path:
        out_path = Path(output_md_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        images_dir = out_path.parent / f"{out_path.stem}_images"

        lines: List[str] = []
        img_counter = 0

        for page in doc_ast.pages:
            for block in page.blocks:
                if block.block_type == BlockType.HEADING:
                    level = min(max(block.heading_level or 2, 1), 6)
                    txt = _spans_to_markdown(block.spans, is_heading=True).replace("\n", " ")
                    if txt:
                        lines.append(f"{'#' * level} {txt}\n")

                elif block.block_type == BlockType.PARAGRAPH:
                    txt = _spans_to_markdown(block.spans)
                    if txt:
                        lines.append(f"{_escape_paragraph_lines(txt)}\n")

                elif block.block_type == BlockType.CAPTION:
                    txt = _spans_to_markdown(block.spans)
                    if txt:
                        lines.append(f"*{txt}*\n")

                elif block.block_type == BlockType.FORMULA_BLOCK:
                    if block.latex:
                        tag_str = ""
                        if block.equation_number:
                            clean_num = block.equation_number.strip().lstrip("(").rstrip(")")
                            tag_str = f" \\tag{{{clean_num}}}"
                        lines.append(f"$$\n{block.latex}{tag_str}\n$$\n")
                    elif block.image_bytes:
                        img_counter += 1
                        rel_img = self._save_image(images_dir, out_path.parent, img_counter, block.image_bytes)
                        cap_suffix = f" *{block.equation_number}*" if block.equation_number else ""
                        lines.append(f"![Formula {img_counter}]({rel_img}){cap_suffix}\n")

                elif block.block_type == BlockType.TABLE:
                    md_table = _html_table_to_markdown(block.html_table) if block.html_table else ""
                    if md_table:
                        lines.append(f"{md_table}\n")
                    elif block.image_bytes:
                        img_counter += 1
                        rel_img = self._save_image(images_dir, out_path.parent, img_counter, block.image_bytes)
                        lines.append(f"![Table {img_counter}]({rel_img})\n")

                elif block.block_type == BlockType.FIGURE and block.image_bytes:
                    img_counter += 1
                    rel_img = self._save_image(images_dir, out_path.parent, img_counter, block.image_bytes)
                    lines.append(f"![Figure {img_counter}]({rel_img})\n")

        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path

    @staticmethod
    def _save_image(images_dir: Path, base_dir: Path, idx: int, image_bytes: bytes) -> str:
        images_dir.mkdir(parents=True, exist_ok=True)
        img_path = images_dir / f"fig_{idx:03d}.png"
        img_path.write_bytes(image_bytes)
        return img_path.relative_to(base_dir).as_posix()
