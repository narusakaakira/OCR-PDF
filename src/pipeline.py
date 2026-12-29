from __future__ import annotations

import io
import queue
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from src.ai.formula import FormulaRecognizer
from src.ai.layout import LayoutAnalyzer
from src.ai.ocr_text import TextOCR
from src.ai.table import TableRecognizer
from src.builders.docx_builder import DocxBuilder
from src.builders.md_builder import MdBuilder
from src.core.noise_filter import (
    filter_layout_noise,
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
) -> List[NativeTextSpan]:
    x1, y1, x2, y2 = bbox
    matched: List[NativeTextSpan] = []
    for sp in spans:
        sx1, sy1, sx2, sy2 = sp.bbox
        cx = (sx1 + sx2) * 0.5
        cy = (sy1 + sy2) * 0.5
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            matched.append(sp)
    matched.sort(key=lambda s: (s.bbox[1] // 12, s.bbox[0]))
    return matched


def _merge_native_spans(native_spans: List[NativeTextSpan]) -> List[InlineSpan]:
    if not native_spans:
        return []
    merged: List[InlineSpan] = []
    prev_y = native_spans[0].bbox[1]
    for idx, sp in enumerate(native_spans):
        text = sp.text
        if idx > 0:
            if abs(sp.bbox[1] - prev_y) > 8 and not text.startswith(" "):
                text = " " + text
            elif merged and not merged[-1].text.endswith((" ", "\n")) and not text.startswith(
                (" ", ",", ".", ";", ":", ")", "]")
            ):
                text = " " + text
        prev_y = sp.bbox[1]

        if merged and merged[-1].bold == sp.bold and merged[-1].italic == sp.italic:
            merged[-1].text += text
        else:
            merged.append(InlineSpan(text=text, bold=sp.bold, italic=sp.italic))
    return merged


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
                f"Formula(UniMERNet)={self.formula_recognizer.active_device} ({self.formula_recognizer.dtype}) | "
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
        formula_tasks: List[Tuple[ContentBlock, np.ndarray]] = []
        ocr_text_tasks: List[Tuple[ContentBlock, np.ndarray]] = []
        table_tasks: List[Tuple[ContentBlock, np.ndarray]] = []

        # 2. Classify regions, fulfill native text fast-path immediately, and queue GPU crops
        for loaded_page, cleaned_rgb, raw_regions in zip(window_pages, cleaned_images, batch_raw_regions):
            filtered = filter_layout_noise(raw_regions, loaded_page.height)
            ordered = sort_reading_order(filtered, loaded_page.width)

            if not ordered and loaded_page.is_native_text and loaded_page.native_spans:
                spans = _merge_native_spans(loaded_page.native_spans)
                fallback_block = ContentBlock(
                    block_type=BlockType.PARAGRAPH,
                    bbox=(0, 0, loaded_page.width, loaded_page.height),
                    reading_order=0,
                    spans=spans,
                )
                page_drafts.append((loaded_page, [fallback_block], True))
                continue

            draft_blocks: List[ContentBlock] = []
            for idx, region in enumerate(ordered):
                block_type = _map_label_to_block_type(region.label)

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
                    crop = _crop_rgb(cleaned_rgb, region.bbox, pad=6)
                    if crop.size == 0:
                        continue
                    blk = ContentBlock(
                        block_type=BlockType.TABLE,
                        bbox=region.bbox,
                        reading_order=idx,
                    )
                    draft_blocks.append(blk)
                    table_tasks.append((blk, crop))

                elif block_type == BlockType.FORMULA_BLOCK:
                    crop = _crop_rgb(cleaned_rgb, region.bbox, pad=6)
                    if crop.size == 0:
                        continue
                    blk = ContentBlock(
                        block_type=BlockType.FORMULA_BLOCK,
                        bbox=region.bbox,
                        reading_order=idx,
                    )
                    draft_blocks.append(blk)
                    formula_tasks.append((blk, crop))

                else:  # HEADING, PARAGRAPH, CAPTION
                    spans: List[InlineSpan] = []
                    heading_level = 2 if block_type == BlockType.HEADING else 0

                    if loaded_page.is_native_text and loaded_page.native_spans:
                        matched = _spans_inside_bbox(loaded_page.native_spans, region.bbox)
                        if matched:
                            spans = _merge_native_spans(matched)
                            if block_type == BlockType.HEADING:
                                avg_sz = sum(s.font_size for s in matched) / len(matched)
                                heading_level = 1 if avg_sz >= 16 else (2 if avg_sz >= 13 else 3)

                    blk = ContentBlock(
                        block_type=block_type,
                        bbox=region.bbox,
                        reading_order=idx,
                        heading_level=heading_level,
                        spans=spans,
                    )

                    if spans:
                        draft_blocks.append(blk)
                    else:
                        crop = _crop_rgb(cleaned_rgb, region.bbox, pad=4)
                        if crop.size == 0:
                            continue
                        draft_blocks.append(blk)
                        ocr_text_tasks.append((blk, crop))

            page_drafts.append((loaded_page, draft_blocks, False))

        # 3. True GPU Tensor Batching for all formulas in the 8-page window
        if formula_tasks:
            f_crops = [crop for _, crop in formula_tasks]
            latex_list = self.formula_recognizer.recognize_batch(
                f_crops,
                batch_size=self.formula_batch_size,
            )
            for (blk, crop), latex in zip(formula_tasks, latex_list):
                blk.latex = latex
                if not latex:
                    blk.image_bytes = _encode_png(crop)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 4. True GPU Tensor Batching for all non-native/scanned Vietnamese text regions
        if ocr_text_tasks:
            t_crops = [crop for _, crop in ocr_text_tasks]
            ocr_texts = self.text_ocr.recognize_batch(
                t_crops,
                batch_size=self.ocr_batch_size,
            )
            for (blk, _), ocr_txt in zip(ocr_text_tasks, ocr_texts):
                if ocr_txt:
                    blk.spans = [
                        InlineSpan(
                            text=ocr_txt,
                            bold=(blk.block_type == BlockType.HEADING),
                        )
                    ]

        # 5. Table structure & Vietnamese cell OCR
        for blk, crop in table_tasks:
            html_table = self.table_recognizer.recognize(crop)
            blk.html_table = html_table
            if not html_table:
                blk.image_bytes = _encode_png(crop)

        # 6. Finalize PageASTs (drop empty text blocks or isolated page-number strips)
        window_asts: List[PageAST] = []
        for loaded_page, draft_blocks, is_fallback_native in page_drafts:
            if is_fallback_native:
                window_asts.append(
                    PageAST(
                        page_number=loaded_page.page_number,
                        width=loaded_page.width,
                        height=loaded_page.height,
                        is_native_text=True,
                        blocks=draft_blocks,
                    )
                )
                continue

            valid_blocks: List[ContentBlock] = []
            for blk in draft_blocks:
                if blk.block_type in (BlockType.HEADING, BlockType.PARAGRAPH, BlockType.CAPTION):
                    full_txt = "".join(s.text for s in blk.spans).strip()
                    if not full_txt or is_page_number_text(full_txt):
                        continue
                valid_blocks.append(blk)

            for new_order, blk in enumerate(valid_blocks):
                blk.reading_order = new_order

            window_asts.append(
                PageAST(
                    page_number=loaded_page.page_number,
                    width=loaded_page.width,
                    height=loaded_page.height,
                    is_native_text=loaded_page.is_native_text,
                    blocks=valid_blocks,
                )
            )

        return window_asts

    def _process_single_page(self, loaded_page: LoadedPage) -> PageAST:
        return self._process_page_window([loaded_page])[0]
