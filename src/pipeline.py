from __future__ import annotations

import html as html_lib
import io
import queue
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from src.ai.formula import FormulaRecognizer
from src.ai.layout import LayoutAnalyzer
from src.ai.ocr_text import TextOCR
from src.ai.table import TableCellSpec, TableRecognizer
from src.builders.docx_builder import DocxBuilder
from src.builders.math_converter import _has_balanced_braces
from src.builders.md_builder import MdBuilder
from src.core.noise_filter import (
    filter_layout_noise,
    is_footer_boilerplate_text,
    is_page_number_text,
    sort_reading_order,
    suppress_watermark_image,
)
from src.core.pdf_loader import LoadedPage, NativeTextSpan, get_pdf_page_count, iter_pdf_pages
from src.models.ast_schema import (
    BlockType,
    ContentBlock,
    DocumentAST,
    InlineSpan,
    PageAST,
)

ProgressCallback = Callable[[int, int, str], None]

_TOC_DOT_LEADER_RE = re.compile(r"\.{4,}\s*(?:[ivxlcdm]+|\d{1,4})\s*$", re.IGNORECASE)
_TOC_START_DOTS_RE = re.compile(r"^\.{4,}")
_STRUCTURED_LINE_START_RE = re.compile(
    r"^(?:Hình\s+\d|Bảng\s+\d|CHƯƠNG\s+\d|PHỤ\s+LỤC|BÀI\s+TẬP|MỤC\s+LỤC|LỜI\s+NÓI\s+ĐẦU|DANH\s+MỤC|TÀI\s+LIỆU\s+THAM\s+KHẢO)",
    re.IGNORECASE,
)
_LIST_ITEM_START_RE = re.compile(r"^(?:[-+•▪➢❖✓]|\([a-z0-9]{1,2}\)|[a-z]\))\s+\S", re.IGNORECASE)
_NUMBERED_SEC_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+\S")
_CHAPTER_HEADING_RE = re.compile(r"^CHƯƠNG\s+\d+\b", re.IGNORECASE)
_MAJOR_FRONT_BACK_RE = re.compile(
    r"^(?:LỜI\s+NÓI\s+ĐẦU|MỤC\s+LỤC|BẢNG\s+THUẬT\s+NGỮ\s+VIẾT\s+TẮT|BẢNG\s+DANH\s+MỤC\b.*|DANH\s+MỤC\s+CÁC\b.*|TÀI\s+LIỆU\s+THAM\s+KHẢO|PHỤ\s+LỤC\b.*)$",
    re.IGNORECASE,
)
_EXERCISE_HEADING_RE = re.compile(r"^BÀI\s+TẬP(?:\s+CHƯƠNG\s+\d+)?\b", re.IGNORECASE)
_EXAMPLE_PREFIX_RE = re.compile(r"^Ví\s+dụ\s+\d+\b", re.IGNORECASE)
_ALLOWED_MATH_UNICODE = set("−–—×÷±≤≥≠≈∞∑∏∫√∂∆∇∈∉⊂⊃∪∩°µΩπθλσωαβγδ")
_PROSE_CONT_ENDINGS = (",", "và", "hoặc", "của", "trong", "cho", "với", "là", "được", "có", "các", "như", "khi", "để", "từ", "trên", "theo")


def _crop_rgb(image_rgb: np.ndarray, bbox: Tuple[int, int, int, int], pad: int = 4) -> np.ndarray:
    h, w, _ = image_rgb.shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    return image_rgb[y1:y2, x1:x2]


def _encode_png(image_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _spans_inside_bbox(
    spans: List[NativeTextSpan],
    bbox: Tuple[int, int, int, int],
    tol: int = 2,
) -> List[NativeTextSpan]:
    x1, y1, x2, y2 = bbox
    matched: List[NativeTextSpan] = []
    for sp in spans:
        sx1, sy1, sx2, sy2 = sp.bbox
        cx = (sx1 + sx2) * 0.5
        cy = (sy1 + sy2) * 0.5
        if (x1 - tol) <= cx <= (x2 + tol) and (y1 - tol) <= cy <= (y2 + tol):
            matched.append(sp)
    return matched


def _group_spans_into_lines(
    spans: Sequence[NativeTextSpan],
    page_height: int = 0,
) -> List[List[NativeTextSpan]]:
    """
    Cluster spans into horizontal text lines by baseline/vertical-center proximity
    (avoiding hard modulo bucket splits when CambriaMath ascenders exceed TimesNewRoman),
    then order spans strictly left-to-right within each line.
    """
    if not spans:
        return []

    def _ref_y(s: NativeTextSpan) -> float:
        return s.origin_y if s.origin_y > 0.0 else 0.5 * (s.bbox[1] + s.bbox[3])

    by_y = sorted(spans, key=lambda s: (_ref_y(s), s.bbox[0]))
    raw_lines: List[List[NativeTextSpan]] = []
    line_ys: List[float] = []
    line_hs: List[float] = []

    for sp in by_y:
        ry = _ref_y(sp)
        sh = max(8.0, float(sp.bbox[3] - sp.bbox[1]))
        placed = False
        # Check most recent lines in case superscripts/subscripts slightly shifted baseline order
        for l_idx in range(len(raw_lines) - 1, max(-1, len(raw_lines) - 4), -1):
            tol = max(12.0, 0.52 * max(line_hs[l_idx], sh))
            if abs(ry - line_ys[l_idx]) <= tol:
                grp = raw_lines[l_idx]
                grp.append(sp)
                # Keep baseline anchored primarily on main-size spans rather than tiny subscripts
                main_ys = [_ref_y(x) for x in grp if x.font_size >= max(s.font_size for s in grp) * 0.85]
                line_ys[l_idx] = sum(main_ys) / len(main_ys)
                line_hs[l_idx] = max(line_hs[l_idx], sh)
                placed = True
                break
        if not placed:
            raw_lines.append([sp])
            line_ys.append(ry)
            line_hs.append(sh)

    # Sort lines top-to-bottom and spans left-to-right, dropping margin page numbers / footer watermarks
    paired = sorted(zip(line_ys, raw_lines), key=lambda item: item[0])
    clean_lines: List[List[NativeTextSpan]] = []
    for _, grp in paired:
        grp.sort(key=lambda s: s.bbox[0])
        line_txt = "".join(s.text for s in grp).strip()
        if not line_txt:
            continue
        ly1 = min(s.bbox[1] for s in grp)
        ly2 = max(s.bbox[3] for s in grp)
        if page_height > 0:
            if is_footer_boilerplate_text(line_txt, ly1, page_height):
                continue
            if (ly2 <= page_height * 0.08 or ly1 >= page_height * 0.90) and is_page_number_text(line_txt):
                continue
        clean_lines.append(grp)
    return clean_lines


def _safe_fallback_text(cluster: Sequence[NativeTextSpan]) -> Optional[str]:
    """Return clean readable fallback text for inline math clusters when non-garbled."""
    raw = "".join(s.text for s in cluster).strip()
    if not raw or len(raw) > 40:
        return None
    if any(ord(ch) >= 0xE000 or ord(ch) < 32 or ch == "\ufffd" for ch in raw):
        return None
    # Reject Type3/remapped math encodings such as ',(!)' or 'î$(!)'
    if "(!)" in raw or any(ch in raw for ch in ("î", "ë", "ï", "â", "ã", "ä", "å")):
        return None
    return raw


def _has_vietnamese_diacritics(text: str) -> bool:
    return any(ord(ch) > 127 and ch not in _ALLOWED_MATH_UNICODE for ch in text)


def _can_attach_to_inline_math(sp: NativeTextSpan, base_font_sz: float) -> bool:
    if sp.needs_math_ocr:
        return True
    t = sp.text.strip()
    if not t or _has_vietnamese_diacritics(t):
        return False
    # Subscript / superscript token immediately adjacent to math
    if sp.font_size < base_font_sz * 0.86 and len(t) <= 6:
        return True
    # Short math operator, bracket, digit, or single italic Latin variable touching a math glyph
    if len(t) <= 4:
        alpha_chars = [c for c in t if c.isalpha()]
        if not alpha_chars:
            return all(c in "0123456789+-−=<>()[]{}|/,.:;^_*!'" for c in t)
        if len(alpha_chars) == 1 and sp.italic:
            return True
    return False


def _should_preserve_newline(
    prev_line: Sequence[NativeTextSpan],
    next_line: Sequence[NativeTextSpan],
    block_bbox: Tuple[int, int, int, int],
    block_type: BlockType,
) -> bool:
    if block_type in (BlockType.HEADING, BlockType.CAPTION):
        return False
    prev_txt = "".join(s.text for s in prev_line).strip()
    next_txt = "".join(s.text for s in next_line).strip()
    if not prev_txt or not next_txt:
        return False

    if _TOC_DOT_LEADER_RE.search(prev_txt) or _TOC_START_DOTS_RE.match(prev_txt):
        return True
    if _TOC_DOT_LEADER_RE.search(next_txt):
        return True
    if _STRUCTURED_LINE_START_RE.match(next_txt) or _LIST_ITEM_START_RE.match(next_txt):
        return True
    if _NUMBERED_SEC_RE.match(next_txt) and (
        "...." in next_txt or "...." in prev_txt or bool(re.search(r"\s\d{1,3}$", next_txt))
    ):
        return True

    bx1, _, bx2, _ = block_bbox
    block_w = bx2 - bx1
    prev_x2 = max(s.bbox[2] for s in prev_line)
    prev_x1 = min(s.bbox[0] for s in prev_line)
    next_x1 = min(s.bbox[0] for s in next_line)
    if block_w >= 420 and prev_x2 < (bx2 - 0.22 * block_w) and next_x1 <= (prev_x1 + 0.15 * block_w):
        low_prev = prev_txt.lower()
        if not any(low_prev.endswith(w) for w in _PROSE_CONT_ENDINGS):
            return True
    return False


def _build_spans_and_inline_tasks(
    matched_spans: Sequence[NativeTextSpan],
    block_bbox: Tuple[int, int, int, int],
    block_type: BlockType,
    cleaned_rgb: Optional[np.ndarray],
    page_height: int,
    inline_formula_tasks: Optional[List[Tuple[InlineSpan, np.ndarray]]] = None,
) -> List[InlineSpan]:
    """
    Convert native spans into InlineSpan runs while:
    - preserving exact reading order on each line,
    - preserving line breaks on TOC / Lists / short lines,
    - surgically clustering broken math-font spans (CambriaMath/Symbol) into inline UniMERNet crops.
    """
    lines = _group_spans_into_lines(matched_spans, page_height=page_height)
    if not lines:
        return []

    merged: List[InlineSpan] = []

    def _append_text_span(txt: str, bold: bool, italic: bool) -> None:
        if not txt:
            return
        if (
            merged
            and not merged[-1].is_formula
            and merged[-1].bold == bold
            and merged[-1].italic == italic
        ):
            merged[-1].text += txt
        else:
            merged.append(InlineSpan(text=txt, bold=bold, italic=italic))

    for line_idx, line_spans in enumerate(lines):
        if line_idx > 0:
            sep = "\n" if _should_preserve_newline(lines[line_idx - 1], line_spans, block_bbox, block_type) else " "
            if merged and not merged[-1].is_formula:
                if sep == "\n" or not merged[-1].text.endswith((" ", "\n")):
                    merged[-1].text = merged[-1].text.rstrip(" ") + sep if sep == "\n" else merged[-1].text + " "
            else:
                _append_text_span(sep, False, False)

        base_sz = max(s.font_size for s in line_spans)
        line_h = max(10, max(s.bbox[3] - s.bbox[1] for s in line_spans))
        max_math_gap = max(14, int(0.45 * line_h))

        # Partition line_spans into clean text spans vs contiguous inline math clusters
        n = len(line_spans)
        in_math = [sp.needs_math_ocr for sp in line_spans]
        if any(in_math) and cleaned_rgb is not None and inline_formula_tasks is not None:
            # Absorb touching subscripts/superscripts/operators into adjacent math spans
            changed = True
            while changed:
                changed = False
                for i in range(n):
                    if in_math[i] or not _can_attach_to_inline_math(line_spans[i], base_sz):
                        continue
                    touch_left = i > 0 and in_math[i - 1] and (line_spans[i].bbox[0] - line_spans[i - 1].bbox[2]) <= 10
                    touch_right = (
                        i + 1 < n
                        and in_math[i + 1]
                        and (line_spans[i + 1].bbox[0] - line_spans[i].bbox[2]) <= 10
                    )
                    if touch_left or touch_right:
                        in_math[i] = True
                        changed = True

            idx = 0
            while idx < n:
                if not in_math[idx]:
                    sp = line_spans[idx]
                    txt = sp.text
                    if idx > 0 and merged:
                        prev_is_formula = merged[-1].is_formula
                        prev_txt = merged[-1].text
                        if (prev_is_formula or (prev_txt and not prev_txt.endswith((" ", "\n", "(", "[")))) and not txt.startswith(
                            (" ", ",", ".", ";", ":", ")", "]", "?", "!")
                        ):
                            txt = " " + txt
                    _append_text_span(txt, sp.bold, sp.italic)
                    idx += 1
                else:
                    end_i = idx + 1
                    while end_i < n and in_math[end_i]:
                        gap = line_spans[end_i].bbox[0] - line_spans[end_i - 1].bbox[2]
                        if gap > max_math_gap:
                            break
                        end_i += 1
                    cluster = line_spans[idx:end_i]
                    single_txt = cluster[0].text.strip() if len(cluster) == 1 else ""
                    if (
                        len(cluster) == 1
                        and "cambriamath" in cluster[0].font_name.lower()
                        and len(single_txt) == 1
                        and single_txt.isascii()
                        and single_txt.isalpha()
                    ):
                        if merged and not merged[-1].is_formula and merged[-1].text and not merged[-1].text.endswith((" ", "\n", "(", "[")):
                            merged[-1].text += " "
                        merged.append(InlineSpan(text="", is_formula=True, latex=single_txt, fallback_text=single_txt))
                        idx = end_i
                        continue

                    mx1 = min(s.bbox[0] for s in cluster)
                    my1 = min(s.bbox[1] for s in cluster)
                    mx2 = max(s.bbox[2] for s in cluster)
                    my2 = max(s.bbox[3] for s in cluster)
                    h_img, w_img = cleaned_rgb.shape[:2]
                    left_lim = line_spans[idx - 1].bbox[2] if idx > 0 else 0
                    right_lim = line_spans[end_i].bbox[0] if end_i < n else w_img
                    cx1 = max(left_lim, max(0, mx1 - 2))
                    cx2 = min(right_lim, min(w_img, mx2 + 2))
                    cy1 = max(0, my1 - 4)
                    cy2 = min(h_img, my2 + 4)
                    m_crop = cleaned_rgb[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.empty((0, 0, 3), dtype=np.uint8)
                    if m_crop.size > 0:
                        if merged and not merged[-1].is_formula and merged[-1].text and not merged[-1].text.endswith((" ", "\n", "(", "[")):
                            merged[-1].text += " "
                        f_span = InlineSpan(
                            text="",
                            is_formula=True,
                            latex="",
                            fallback_text=_safe_fallback_text(cluster),
                        )
                        merged.append(f_span)
                        inline_formula_tasks.append((f_span, m_crop))
                    idx = end_i
        else:
            for idx, sp in enumerate(line_spans):
                txt = sp.text
                if idx > 0 and merged and not merged[-1].text.endswith((" ", "\n", "(", "[")) and not txt.startswith(
                    (" ", ",", ".", ";", ":", ")", "]", "?", "!")
                ):
                    txt = " " + txt
                _append_text_span(txt, sp.bold, sp.italic)

    return merged


def _merge_native_spans(native_spans: List[NativeTextSpan]) -> List[InlineSpan]:
    """Backward-compatible native span merger without image cropping."""
    if not native_spans:
        return []
    bbox = (
        min(s.bbox[0] for s in native_spans),
        min(s.bbox[1] for s in native_spans),
        max(s.bbox[2] for s in native_spans),
        max(s.bbox[3] for s in native_spans),
    )
    return _build_spans_and_inline_tasks(native_spans, bbox, BlockType.PARAGRAPH, None, 0, None)


_EQUATION_NUM_ONLY_RE = re.compile(r"^\(\s*\d+(?:\.\d+)*[a-z]?\s*\)$", re.IGNORECASE)


def _refine_block_heading(
    block_type: BlockType,
    spans: Sequence[InlineSpan],
    matched_native: Sequence[NativeTextSpan],
) -> Tuple[BlockType, int]:
    """
    Assign accurate H1..H4 hierarchy using section numbering + rounded font sizes,
    promote missed bold section headers, and keep Captions / TOC / Example lines out of the Outline menu.
    """
    plain = "".join(("math" if s.is_formula else s.text) for s in spans).strip()
    clean_head = plain.lstrip("•▪➢❖✓-+ \t").strip()
    if _EQUATION_NUM_ONLY_RE.match(clean_head):
        return BlockType.CAPTION, 0
    if block_type == BlockType.CAPTION:
        return BlockType.CAPTION, 0
    if not clean_head:
        return block_type, (2 if block_type == BlockType.HEADING else 0)

    # Never allow TOC dot-leader lines to become headings
    if _TOC_DOT_LEADER_RE.search(clean_head) or "....." in clean_head:
        return BlockType.PARAGRAPH, 0

    # Keep 'Ví dụ X:' inside body paragraphs rather than polluting chapter/section outline
    if block_type == BlockType.HEADING and _EXAMPLE_PREFIX_RE.match(clean_head):
        for s in spans:
            if not s.is_formula:
                s.bold = True
        return BlockType.PARAGRAPH, 0

    non_math_native = [s for s in matched_native if not s.needs_math_ocr and s.text.strip()]
    avg_sz = (
        round(sum(s.font_size for s in non_math_native) / len(non_math_native), 1)
        if non_math_native
        else (round(sum(s.font_size for s in matched_native) / len(matched_native), 1) if matched_native else 12.0)
    )
    all_bold = bool(non_math_native) and all(s.bold for s in non_math_native)
    is_single_line = "\n" not in clean_head and len(clean_head) <= 150

    if block_type == BlockType.PARAGRAPH:
        if all_bold and is_single_line:
            if _CHAPTER_HEADING_RE.match(clean_head) or _MAJOR_FRONT_BACK_RE.match(clean_head):
                return BlockType.HEADING, 1
            if _EXERCISE_HEADING_RE.match(clean_head):
                return BlockType.HEADING, 2
            sec_m = _NUMBERED_SEC_RE.match(clean_head)
            if sec_m:
                depth = min(4, sec_m.group(1).count(".") + 1)
                return BlockType.HEADING, depth
        return BlockType.PARAGRAPH, 0

    # Block is already BlockType.HEADING
    if _CHAPTER_HEADING_RE.match(clean_head) or _MAJOR_FRONT_BACK_RE.match(clean_head):
        return BlockType.HEADING, 1
    if _EXERCISE_HEADING_RE.match(clean_head):
        return BlockType.HEADING, 2
    sec_m = _NUMBERED_SEC_RE.match(clean_head)
    if sec_m:
        return BlockType.HEADING, min(4, sec_m.group(1).count(".") + 1)

    lvl = 1 if avg_sz >= 15.5 else (2 if avg_sz >= 12.8 else 3)
    return BlockType.HEADING, lvl


def _is_false_positive_formula_region(matched_native: Sequence[NativeTextSpan]) -> bool:
    """Detect Vietnamese prose/list paragraphs misclassified by YOLO as isolate_formula."""
    if not matched_native:
        return False
    clean_alpha = 0
    math_chars = 0
    vn_words = 0
    for sp in matched_native:
        t = sp.text.strip()
        if not t:
            continue
        if sp.needs_math_ocr:
            math_chars += len(t)
        else:
            clean_alpha += sum(c.isalpha() for c in t)
            if _has_vietnamese_diacritics(t):
                vn_words += sum(1 for w in t.split() if _has_vietnamese_diacritics(w))
    return vn_words >= 2 and clean_alpha >= 16 and clean_alpha >= math_chars


def _split_trailing_vietnamese_from_formula(
    matched_native: Sequence[NativeTextSpan],
    region_bbox: Tuple[int, int, int, int],
) -> Optional[Tuple[Tuple[int, int, int, int], List[NativeTextSpan]]]:
    """
    If a formula block has a trailing Vietnamese prose clause on the right (e.g. 'với m = số nguyên dương'),
    return (trimmed_formula_bbox, trailing_spans) so UniMERNet only crops the math portion.
    """
    if not matched_native:
        return None
    fx1, fy1, fx2, fy2 = region_bbox
    fw = fx2 - fx1
    if fw < 120:
        return None

    vn_spans = [
        sp for sp in matched_native
        if not sp.needs_math_ocr and _has_vietnamese_diacritics(sp.text)
    ]
    if not vn_spans:
        return None

    min_vn_x = min(sp.bbox[0] for sp in vn_spans)
    # Only split when Vietnamese text clearly sits in the right portion of the formula block
    if min_vn_x <= fx1 + 0.30 * fw:
        return None

    # Include any non-math/math spans starting near or after min_vn_x (e.g. 'với m = số nguyên dương')
    split_x = min_vn_x
    for sp in matched_native:
        if sp.bbox[0] >= min_vn_x - 60 and sp.text.strip().lower() in ("với", "khi", "nếu", "thì", "và", "hoặc"):
            split_x = min(split_x, sp.bbox[0])

    trailing = [sp for sp in matched_native if sp.bbox[0] >= split_x - 4]
    if not trailing or split_x <= fx1 + 30:
        return None
    return (fx1, fy1, max(fx1 + 20, split_x - 4), fy2), trailing


def _format_clean_native_cell_html(cell_spans: Sequence[NativeTextSpan]) -> str:
    """Format a pure native-text table cell into HTML while preserving <sub> / <sup> scripts."""
    lines = _group_spans_into_lines(cell_spans, page_height=0)
    if not lines:
        return ""
    line_htmls: List[str] = []
    for grp in lines:
        base_sz = max(s.font_size for s in grp)
        main_origins = [s.origin_y for s in grp if s.font_size >= base_sz * 0.85 and s.origin_y > 0]
        base_origin = sum(main_origins) / len(main_origins) if main_origins else 0.0

        parts: List[str] = []
        for idx, sp in enumerate(grp):
            raw = sp.text
            is_sub = False
            is_sup = False
            if base_origin > 0 and sp.origin_y > 0 and sp.font_size < base_sz * 0.84 and len(raw.strip()) <= 10:
                dy = sp.origin_y - base_origin
                if dy >= 1.8:
                    is_sub = True
                elif dy <= -1.8:
                    is_sup = True

            if idx > 0 and not is_sub and not is_sup:
                prev_raw = grp[idx - 1].text
                if not prev_raw.endswith(" ") and not raw.startswith((" ", ",", ".", ";", ":", ")", "]")):
                    parts.append(" ")

            esc = html_lib.escape(raw.strip() if (is_sub or is_sup) else raw)
            if is_sub and esc:
                parts.append(f"<sub>{esc}</sub>")
            elif is_sup and esc:
                parts.append(f"<sup>{esc}</sup>")
            else:
                parts.append(esc)
        joined = "".join(parts).strip()
        if joined:
            line_htmls.append(joined)
    return " ".join(line_htmls)


def _map_label_to_block_type(label: str) -> BlockType:
    norm = label.lower().strip()
    if norm == "title":
        return BlockType.HEADING
    if norm == "table":
        return BlockType.TABLE
    if "formula" in norm and "caption" not in norm:
        return BlockType.FORMULA_BLOCK
    if norm == "figure":
        return BlockType.FIGURE
    if "caption" in norm:
        return BlockType.CAPTION
    return BlockType.PARAGRAPH


class ConversionPipeline:
    def __init__(
        self,
        dpi: int = 300,
        page_batch_size: int = 8,
        formula_batch_size: int = 16,
        ocr_batch_size: int = 48,
    ) -> None:
        self.dpi = dpi
        self.page_batch_size = max(1, page_batch_size)
        self.formula_batch_size = max(1, formula_batch_size)
        self.ocr_batch_size = max(1, ocr_batch_size)

        self._warmed_up = False
        self.layout_analyzer: Optional[LayoutAnalyzer] = None
        self.text_ocr: Optional[TextOCR] = None
        self.table_recognizer: Optional[TableRecognizer] = None
        self.formula_recognizer: Optional[FormulaRecognizer] = None
        self.docx_builder = DocxBuilder()
        self.md_builder = MdBuilder()

    def warm_up(self, log_cb: Optional[Callable[[str], None]] = None) -> None:
        if self._warmed_up:
            return
        if log_cb:
            log_cb("Đang khởi tạo tổ hợp model AI (DocLayout-YOLO + UniMERNet + VietOCR + RapidTable) lên GPU...")

        self.layout_analyzer = LayoutAnalyzer()
        self.text_ocr = TextOCR(use_cuda=True)
        self.table_recognizer = TableRecognizer(text_ocr=self.text_ocr, use_cuda=True)
        self.formula_recognizer = FormulaRecognizer()
        self._warmed_up = True

        if log_cb:
            log_cb(
                "Trạng thái thiết bị: "
                f"Layout={self.layout_analyzer.device} | "
                f"Formula({self.formula_recognizer.model_variant})={self.formula_recognizer.active_device} ({self.formula_recognizer.dtype}) | "
                f"TextDet={self.text_ocr.det_device} + VietOCR={self.text_ocr.rec_device} | "
                f"Table={self.table_recognizer.active_provider}"
            )
            warnings: List[str] = []
            if not self.layout_analyzer.device.startswith("cuda"):
                warnings.append("DocLayout-YOLO đang chạy trên CPU.")
            if self.formula_recognizer.fallback_warning:
                warnings.append(self.formula_recognizer.fallback_warning)
            warnings.extend(self.text_ocr.fallback_warnings)
            if self.table_recognizer.fallback_warning:
                warnings.append(self.table_recognizer.fallback_warning)
            for w_msg in warnings:
                log_cb(f"[CẢNH BÁO] {w_msg}")

    def convert(
        self,
        pdf_path: str | Path,
        output_docx_path: str | Path,
        export_markdown: bool = False,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> Tuple[Path, Optional[Path], float]:
        t0 = time.perf_counter()
        pdf_path_str = str(pdf_path)
        total_pages = get_pdf_page_count(pdf_path_str)

        def _notify(curr: int, msg: str) -> None:
            if progress_cb:
                progress_cb(curr, total_pages, msg)

        self.warm_up(log_cb=lambda m: _notify(0, m))
        assert self.layout_analyzer and self.text_ocr and self.table_recognizer and self.formula_recognizer

        # Multi-threaded CPU producer queue (keeps up to 12 pre-cleaned rendered pages in 32GB RAM)
        page_queue: queue.Queue[Optional[LoadedPage]] = queue.Queue(maxsize=12)
        producer_error: List[BaseException] = []

        def _producer() -> None:
            try:
                for loaded_page in iter_pdf_pages(pdf_path_str, dpi=self.dpi, preclean=True):
                    page_queue.put(loaded_page)
            except BaseException as exc:
                producer_error.append(exc)
            finally:
                page_queue.put(None)

        producer_thread = threading.Thread(target=_producer, daemon=True)
        producer_thread.start()

        pages_ast: List[PageAST] = []
        eof_reached = False

        while not eof_reached:
            window: List[LoadedPage] = []
            first_item = page_queue.get()
            if first_item is None:
                break
            window.append(first_item)

            while len(window) < self.page_batch_size:
                nxt = page_queue.get()
                if nxt is None:
                    eof_reached = True
                    break
                window.append(nxt)

            start_p = window[0].page_number
            end_p = window[-1].page_number
            if start_p == end_p:
                _notify(end_p, f"Đang xử lý GPU trang {start_p}/{total_pages}...")
            else:
                _notify(end_p, f"Đang xử lý batch GPU trang {start_p}–{end_p}/{total_pages}...")

            window_asts = self._process_page_window(window)
            pages_ast.extend(window_asts)

        producer_thread.join()
        if producer_error:
            raise producer_error[0]

        doc_ast = DocumentAST(
            source_path=pdf_path_str,
            total_pages=total_pages,
            pages=pages_ast,
        )

        _notify(total_pages, "Đang dựng file Word (.docx) và chuyển đổi công thức OMML...")
        docx_out = self.docx_builder.build(doc_ast, output_docx_path)

        md_out: Optional[Path] = None
        if export_markdown:
            _notify(total_pages, "Đang xuất thêm file Markdown (.md) cho AI Agent...")
            md_path = Path(output_docx_path).with_suffix(".md")
            md_out = self.md_builder.build(doc_ast, md_path)

        elapsed = time.perf_counter() - t0
        _notify(total_pages, f"Hoàn tất {total_pages} trang trong {elapsed:.2f} giây!")
        return docx_out, md_out, elapsed

    def _process_page_window(self, window_pages: List[LoadedPage]) -> List[PageAST]:
        assert self.layout_analyzer and self.text_ocr and self.table_recognizer and self.formula_recognizer
        if not window_pages:
            return []

        cleaned_images: List[np.ndarray] = [
            pg.cleaned_rgb if pg.cleaned_rgb is not None else suppress_watermark_image(pg.image_rgb)
            for pg in window_pages
        ]

        # 1. Batched GPU Layout Detection across all pages in the window
        batch_raw_regions = self.layout_analyzer.predict_batch(
            cleaned_images,
            batch_size=len(cleaned_images),
        )

        page_drafts: List[Tuple[LoadedPage, List[ContentBlock], bool]] = []
        block_formula_tasks: List[Tuple[ContentBlock, np.ndarray]] = []
        inline_formula_tasks: List[Tuple[InlineSpan, np.ndarray]] = []
        ocr_text_tasks: List[Tuple[ContentBlock, np.ndarray]] = []

        # Table cell drafts: (table_block, table_crop, cells_list, cell_entries)
        # Each cell_entry is dict with {"spec": spec, "html": str, "spans": Optional[List[InlineSpan]], "formula_slot": Optional[int], "ocr_slot": Optional[int]}
        table_drafts: List[Tuple[ContentBlock, np.ndarray, List[Dict[str, object]]]] = []
        table_formula_crops: List[np.ndarray] = []
        table_ocr_crops: List[np.ndarray] = []

        # 2. Classify regions, fulfill native text fast-path, and collect unified GPU batches
        for loaded_page, cleaned_rgb, raw_regions in zip(window_pages, cleaned_images, batch_raw_regions):
            filtered = filter_layout_noise(raw_regions, loaded_page.height)
            ordered = sort_reading_order(filtered, loaded_page.width)

            if not ordered and loaded_page.is_native_text and loaded_page.native_spans:
                full_box = (0, 0, loaded_page.width, loaded_page.height)
                spans = _build_spans_and_inline_tasks(
                    loaded_page.native_spans,
                    full_box,
                    BlockType.PARAGRAPH,
                    cleaned_rgb,
                    loaded_page.height,
                    inline_formula_tasks,
                )
                fallback_block = ContentBlock(
                    block_type=BlockType.PARAGRAPH,
                    bbox=full_box,
                    reading_order=0,
                    spans=spans,
                )
                page_drafts.append((loaded_page, [fallback_block], True))
                continue

            draft_blocks: List[ContentBlock] = []
            for idx, region in enumerate(ordered):
                block_type = _map_label_to_block_type(region.label)

                # Guard against Vietnamese bullet/prose paragraphs misclassified by YOLO as isolate_formula
                if (
                    block_type == BlockType.FORMULA_BLOCK
                    and loaded_page.is_native_text
                    and loaded_page.native_spans
                ):
                    probe_spans = _spans_inside_bbox(loaded_page.native_spans, region.bbox)
                    if _is_false_positive_formula_region(probe_spans):
                        block_type = BlockType.PARAGRAPH

                if block_type == BlockType.FIGURE:
                    crop = _crop_rgb(loaded_page.image_rgb, region.bbox, pad=4)
                    if crop.size == 0:
                        continue
                    draft_blocks.append(
                        ContentBlock(
                            block_type=BlockType.FIGURE,
                            bbox=region.bbox,
                            reading_order=idx,
                            image_bytes=_encode_png(crop),
                        )
                    )

                elif block_type == BlockType.TABLE:
                    pad_t = 6
                    tx1, ty1, tx2, ty2 = region.bbox
                    crop_x0 = max(0, tx1 - pad_t)
                    crop_y0 = max(0, ty1 - pad_t)
                    crop = _crop_rgb(cleaned_rgb, region.bbox, pad=pad_t)
                    if crop.size == 0:
                        continue
                    blk = ContentBlock(
                        block_type=BlockType.TABLE,
                        bbox=region.bbox,
                        reading_order=idx,
                    )
                    draft_blocks.append(blk)

                    cells = self.table_recognizer.detect_cells(crop)
                    if not cells:
                        blk.image_bytes = _encode_png(crop)
                        continue

                    # Partition table native spans cleanly so each span belongs to at most one cell
                    spans_by_cell: List[List[NativeTextSpan]] = [[] for _ in cells]
                    if loaded_page.is_native_text and loaded_page.native_spans:
                        tbl_spans = _spans_inside_bbox(loaded_page.native_spans, (tx1, ty1, tx2, ty2), tol=6)
                        for sp in tbl_spans:
                            scx = 0.5 * (sp.bbox[0] + sp.bbox[2])
                            scy = 0.5 * (sp.bbox[1] + sp.bbox[3])
                            best_ci = -1
                            best_area = 1 << 60
                            for ci, c_spec in enumerate(cells):
                                px1 = crop_x0 + c_spec.bbox[0]
                                py1 = crop_y0 + c_spec.bbox[1]
                                px2 = crop_x0 + c_spec.bbox[2]
                                py2 = crop_y0 + c_spec.bbox[3]
                                if (px1 - 2) <= scx <= (px2 + 2) and (py1 - 2) <= scy <= (py2 + 2):
                                    area = (px2 - px1) * (py2 - py1)
                                    if area < best_area:
                                        best_area = area
                                        best_ci = ci
                            if best_ci >= 0:
                                spans_by_cell[best_ci].append(sp)

                    cell_entries: List[Dict[str, object]] = []
                    ch_img, cw_img = crop.shape[:2]
                    for ci, c_spec in enumerate(cells):
                        cx1, cy1, cx2, cy2 = c_spec.bbox
                        inset_x = 6 if (cx2 - cx1) > 28 else 3
                        inset_y = 6 if (cy2 - cy1) > 24 else 3
                        ix1 = min(max(0, cx2 - 1), cx1 + inset_x)
                        iy1 = min(max(0, cy2 - 1), cy1 + inset_y)
                        ix2 = max(ix1 + 1, min(cw_img, cx2 - inset_x))
                        iy2 = max(iy1 + 1, min(ch_img, cy2 - inset_y))
                        inner_crop = crop[iy1:iy2, ix1:ix2]
                        has_ink = (
                            inner_crop.size > 0
                            and float((cv2.cvtColor(inner_crop, cv2.COLOR_RGB2GRAY) < 200).mean()) >= 0.0028
                        )

                        entry: Dict[str, object] = {
                            "spec": c_spec,
                            "html": "",
                            "spans": None,
                            "formula_slot": None,
                            "ocr_slot": None,
                        }

                        if loaded_page.is_native_text:
                            c_spans = spans_by_cell[ci]
                            if c_spans and not any(s.needs_math_ocr for s in c_spans):
                                entry["html"] = _format_clean_native_cell_html(c_spans)
                            elif c_spans:
                                clean_alpha = sum(
                                    sum(ch.isalpha() for ch in s.text)
                                    for s in c_spans
                                    if not s.needs_math_ocr
                                )
                                if clean_alpha >= 10:
                                    p_cbox = (
                                        crop_x0 + cx1,
                                        crop_y0 + cy1,
                                        crop_x0 + cx2,
                                        crop_y0 + cy2,
                                    )
                                    c_inline = _build_spans_and_inline_tasks(
                                        c_spans,
                                        p_cbox,
                                        BlockType.PARAGRAPH,
                                        cleaned_rgb,
                                        0,
                                        inline_formula_tasks,
                                    )
                                    entry["spans"] = c_inline
                                elif has_ink:
                                    entry["formula_slot"] = len(table_formula_crops)
                                    table_formula_crops.append(inner_crop)
                        else:
                            if has_ink:
                                entry["ocr_slot"] = len(table_ocr_crops)
                                table_ocr_crops.append(inner_crop)

                        cell_entries.append(entry)

                    table_drafts.append((blk, crop, cell_entries))

                elif block_type == BlockType.FORMULA_BLOCK:
                    formula_bbox = region.bbox
                    trailing_vn_spans: List[NativeTextSpan] = []
                    if loaded_page.is_native_text and loaded_page.native_spans:
                        f_probe = _spans_inside_bbox(loaded_page.native_spans, region.bbox)
                        split_res = _split_trailing_vietnamese_from_formula(f_probe, region.bbox)
                        if split_res is not None:
                            formula_bbox, trailing_vn_spans = split_res

                    crop = _crop_rgb(cleaned_rgb, formula_bbox, pad=6)
                    if crop.size == 0:
                        continue
                    blk = ContentBlock(
                        block_type=BlockType.FORMULA_BLOCK,
                        bbox=formula_bbox,
                        reading_order=idx,
                    )
                    draft_blocks.append(blk)
                    block_formula_tasks.append((blk, crop))

                    if trailing_vn_spans:
                        t_bbox = (
                            min(s.bbox[0] for s in trailing_vn_spans),
                            min(s.bbox[1] for s in trailing_vn_spans),
                            max(s.bbox[2] for s in trailing_vn_spans),
                            max(s.bbox[3] for s in trailing_vn_spans),
                        )
                        t_spans = _build_spans_and_inline_tasks(
                            trailing_vn_spans,
                            t_bbox,
                            BlockType.PARAGRAPH,
                            cleaned_rgb,
                            loaded_page.height,
                            inline_formula_tasks,
                        )
                        if t_spans:
                            draft_blocks.append(
                                ContentBlock(
                                    block_type=BlockType.PARAGRAPH,
                                    bbox=t_bbox,
                                    reading_order=idx,
                                    spans=t_spans,
                                )
                            )

                else:  # HEADING, PARAGRAPH, CAPTION
                    spans: List[InlineSpan] = []
                    heading_level = 2 if block_type == BlockType.HEADING else 0

                    if loaded_page.is_native_text and loaded_page.native_spans:
                        matched = _spans_inside_bbox(loaded_page.native_spans, region.bbox)
                        if matched:
                            spans = _build_spans_and_inline_tasks(
                                matched,
                                region.bbox,
                                block_type,
                                cleaned_rgb,
                                loaded_page.height,
                                inline_formula_tasks,
                            )
                            block_type, heading_level = _refine_block_heading(block_type, spans, matched)

                    blk = ContentBlock(
                        block_type=block_type,
                        bbox=region.bbox,
                        reading_order=idx,
                        heading_level=heading_level,
                        spans=spans,
                    )

                    if spans:
                        draft_blocks.append(blk)
                    elif not loaded_page.is_native_text:
                        crop = _crop_rgb(cleaned_rgb, region.bbox, pad=4)
                        if crop.size == 0:
                            continue
                        draft_blocks.append(blk)
                        ocr_text_tasks.append((blk, crop))

            page_drafts.append((loaded_page, draft_blocks, False))

        # 3. Unified GPU Batching for ALL display formulas + inline math spans + table formula cells
        n_blk_f = len(block_formula_tasks)
        n_inl_f = len(inline_formula_tasks)
        all_formula_crops: List[np.ndarray] = (
            [crop for _, crop in block_formula_tasks]
            + [crop for _, crop in inline_formula_tasks]
            + table_formula_crops
        )

        table_formula_results: List[str] = [""] * len(table_formula_crops)
        if all_formula_crops:
            all_latex = self.formula_recognizer.recognize_batch(
                all_formula_crops,
                batch_size=self.formula_batch_size,
            )
            for (blk, crop), latex in zip(block_formula_tasks, all_latex[:n_blk_f]):
                # Keep crisp 300-DPI PNG backup on every formula block so DOCX never leaks broken raw $$...$$
                blk.image_bytes = _encode_png(crop)
                blk.latex = latex if (latex and _has_balanced_braces(latex)) else ""

            for (inl_span, _), latex in zip(inline_formula_tasks, all_latex[n_blk_f : n_blk_f + n_inl_f]):
                cleaned_inl = latex.strip() if latex else ""
                if cleaned_inl and _has_balanced_braces(cleaned_inl) and r"\phantom" not in cleaned_inl:
                    inl_span.latex = cleaned_inl
                elif inl_span.fallback_text:
                    inl_span.is_formula = False
                    inl_span.latex = None
                    inl_span.text = inl_span.fallback_text
                    inl_span.italic = True
                else:
                    inl_span.latex = ""

            raw_tbl_f = all_latex[n_blk_f + n_inl_f :]
            table_formula_results = [
                (lf.strip() if (lf and _has_balanced_braces(lf.strip()) and r"\phantom" not in lf) else "")
                for lf in raw_tbl_f
            ]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 4. Unified GPU Batching for ALL scanned text blocks + scanned table cells
        n_blk_ocr = len(ocr_text_tasks)
        all_ocr_crops: List[np.ndarray] = [crop for _, crop in ocr_text_tasks] + table_ocr_crops
        table_ocr_results: List[str] = [""] * len(table_ocr_crops)

        if all_ocr_crops:
            all_ocr_txts = self.text_ocr.recognize_batch(
                all_ocr_crops,
                batch_size=self.ocr_batch_size,
            )
            for (blk, _), ocr_txt in zip(ocr_text_tasks, all_ocr_txts[:n_blk_ocr]):
                if ocr_txt:
                    blk.spans = [
                        InlineSpan(
                            text=ocr_txt,
                            bold=(blk.block_type == BlockType.HEADING),
                        )
                    ]
            table_ocr_results = all_ocr_txts[n_blk_ocr:]

        # 5. Finalize Hybrid HTML Tables
        for blk, crop, cell_entries in table_drafts:
            assembled_cells: List[Tuple[TableCellSpec, str]] = []
            for entry in cell_entries:
                spec = entry["spec"]  # type: ignore[assignment]
                html_val = str(entry["html"])
                c_spans_list = entry["spans"]
                f_slot = entry["formula_slot"]
                o_slot = entry["ocr_slot"]

                if isinstance(c_spans_list, list):
                    parts: List[str] = []
                    for sp_item in c_spans_list:
                        if sp_item.is_formula and sp_item.latex:
                            esc_l = html_lib.escape(sp_item.latex, quote=True)
                            parts.append(f'<span data-latex="{esc_l}"></span>')
                        elif not sp_item.is_formula and sp_item.text:
                            parts.append(html_lib.escape(sp_item.text.replace("\n", " ")))
                    html_val = "".join(parts).strip()
                elif isinstance(f_slot, int):
                    ltx = table_formula_results[f_slot].strip()
                    if ltx:
                        esc_l = html_lib.escape(ltx, quote=True)
                        html_val = f'<span data-latex="{esc_l}"></span>'
                elif isinstance(o_slot, int):
                    txt_o = table_ocr_results[o_slot].strip()
                    if txt_o:
                        html_val = html_lib.escape(txt_o)

                assembled_cells.append((spec, html_val))  # type: ignore[arg-type]

            html_table = self.table_recognizer.build_html_table(assembled_cells)
            blk.html_table = html_table
            if not html_table:
                blk.image_bytes = _encode_png(crop)

        # 6. Finalize PageASTs (drop empty text blocks, page numbers, or bottom footer boilerplate)
        window_asts: List[PageAST] = []
        for loaded_page, draft_blocks, is_fallback_native in page_drafts:
            valid_blocks: List[ContentBlock] = []
            for blk in draft_blocks:
                if blk.block_type in (BlockType.HEADING, BlockType.PARAGRAPH, BlockType.CAPTION):
                    blk.spans = [
                        s
                        for s in blk.spans
                        if ((s.latex and s.latex.strip()) if s.is_formula else s.text)
                    ]
                    plain_only = "".join(("" if s.is_formula else s.text) for s in blk.spans).strip()
                    full_signal = "".join(
                        ((s.latex or "") if s.is_formula else s.text) for s in blk.spans
                    ).strip()
                    if not full_signal:
                        continue
                    if not is_fallback_native:
                        if is_page_number_text(full_signal):
                            continue
                        if plain_only and is_footer_boilerplate_text(plain_only, blk.bbox[1], loaded_page.height):
                            continue
                valid_blocks.append(blk)

            # Pair standalone equation numbers like '(1.12)' with their adjacent FORMULA_BLOCK on the same row
            merged_blocks: List[ContentBlock] = []
            for blk in valid_blocks:
                if blk.block_type == BlockType.CAPTION and not blk.image_bytes:
                    cap_txt = "".join((s.latex or "") if s.is_formula else s.text for s in blk.spans).strip()
                    if _EQUATION_NUM_ONLY_RE.match(cap_txt):
                        cy_mid = 0.5 * (blk.bbox[1] + blk.bbox[3])
                        paired = False
                        for prev in reversed(merged_blocks):
                            if prev.block_type == BlockType.FORMULA_BLOCK and not prev.equation_number:
                                fy_mid = 0.5 * (prev.bbox[1] + prev.bbox[3])
                                max_h = max(prev.bbox[3] - prev.bbox[1], blk.bbox[3] - blk.bbox[1], 40)
                                if abs(cy_mid - fy_mid) <= 0.75 * max_h:
                                    prev.equation_number = cap_txt
                                    paired = True
                                    break
                        if paired:
                            continue
                merged_blocks.append(blk)

            for new_order, blk in enumerate(merged_blocks):
                blk.reading_order = new_order

            window_asts.append(
                PageAST(
                    page_number=loaded_page.page_number,
                    width=loaded_page.width,
                    height=loaded_page.height,
                    is_native_text=loaded_page.is_native_text,
                    blocks=merged_blocks,
                )
            )

        return window_asts

    def _process_single_page(self, loaded_page: LoadedPage) -> PageAST:
        return self._process_page_window([loaded_page])[0]
