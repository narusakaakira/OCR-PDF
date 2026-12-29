from __future__ import annotations

from pathlib import Path
from typing import List

from bs4 import BeautifulSoup

from src.models.ast_schema import BlockType, ContentBlock, DocumentAST, InlineSpan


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
            txt = " ".join(cell.get_text(" ", strip=True).split()).replace("|", "\\|")
            colspan = max(1, int(cell.get("colspan", 1) or 1))
            row_vals.append(txt)
            for _ in range(colspan - 1):
                row_vals.append("")
        max_cols = max(max_cols, len(row_vals))
        md_rows.append(row_vals)

    if max_cols == 0:
        return ""

    lines: List[str] = []
    for idx, row in enumerate(md_rows):
        padded = row + [""] * (max_cols - len(row))
        lines.append("| " + " | ".join(padded) + " |")
        if idx == 0:
            lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    return "\n".join(lines)


def _spans_to_markdown(spans: List[InlineSpan]) -> str:
    parts: List[str] = []
    for span in spans:
        if span.is_formula and span.latex:
            parts.append(f"${span.latex}$")
        elif span.bold and span.italic:
            parts.append(f"***{span.text}***")
        elif span.bold:
            parts.append(f"**{span.text}**")
        elif span.italic:
            parts.append(f"*{span.text}*")
        else:
            parts.append(span.text)
    return "".join(parts).strip()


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
                    txt = _spans_to_markdown(block.spans)
                    if txt:
                        lines.append(f"{'#' * level} {txt}\n")

                elif block.block_type == BlockType.PARAGRAPH:
                    txt = _spans_to_markdown(block.spans)
                    if txt:
                        lines.append(f"{txt}\n")

                elif block.block_type == BlockType.CAPTION:
                    txt = _spans_to_markdown(block.spans)
                    if txt:
                        lines.append(f"*{txt}*\n")

                elif block.block_type == BlockType.FORMULA_BLOCK:
                    if block.latex:
                        lines.append(f"$$\n{block.latex}\n$$\n")
                    elif block.image_bytes:
                        img_counter += 1
                        rel_img = self._save_image(images_dir, out_path.parent, img_counter, block.image_bytes)
                        lines.append(f"![Formula {img_counter}]({rel_img})\n")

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
