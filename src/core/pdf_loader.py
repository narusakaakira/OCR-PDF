from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import threading
from typing import Iterator, List, Optional, Tuple
import unicodedata

import numpy as np
import pymupdf

from src.core.noise_filter import suppress_watermark_image


@dataclass
class NativeTextSpan:
    text: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in rendered pixel coords
    font_size: float
    bold: bool = False
    italic: bool = False


@dataclass
class LoadedPage:
    page_number: int
    width: int
    height: int
    image_rgb: np.ndarray
    is_native_text: bool
    native_spans: List[NativeTextSpan] = field(default_factory=list)
    cleaned_rgb: Optional[np.ndarray] = None


def _is_watermark_color(color_int: int) -> bool:
    """Detect very light gray/colored text commonly used for watermarks."""
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return luminance > 205  # Very faint text


def _is_garbled_text(text: str) -> bool:
    """Heuristic check for broken PDF font encodings."""
    if not text:
        return False
    replacement_chars = text.count("\ufffd")
    control_chars = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
    return (replacement_chars + control_chars) / max(len(text), 1) > 0.05


def _extract_clean_spans(page: pymupdf.Page, scale: float) -> Tuple[List[NativeTextSpan], bool]:
    """Extract non-watermark, horizontal text spans scaled to rendered image coordinates."""
    raw_dict = page.get_text("dict")
    spans: List[NativeTextSpan] = []
    full_text_parts: List[str] = []

    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:  # Only text blocks
            continue
        for line in block.get("lines", []):
            # Filter diagonal watermark lines (dir != horizontal (1, 0))
            direction = line.get("dir", (1.0, 0.0))
            if abs(direction[0] - 1.0) > 0.15 or abs(direction[1]) > 0.15:
                continue

            for span in line.get("spans", []):
                text = unicodedata.normalize("NFC", span.get("text", ""))
                if not text.strip():
                    continue
                if _is_watermark_color(span.get("color", 0)):
                    continue

                x0, y0, x1, y1 = span["bbox"]
                flags = span.get("flags", 0)
                font_name = span.get("font", "").lower()
                is_bold = bool(flags & 16) or ("bold" in font_name)
                is_italic = bool(flags & 2) or ("italic" in font_name or "oblique" in font_name)

                spans.append(
                    NativeTextSpan(
                        text=text,
                        bbox=(
                            int(round(x0 * scale)),
                            int(round(y0 * scale)),
                            int(round(x1 * scale)),
                            int(round(y1 * scale)),
                        ),
                        font_size=float(span.get("size", 11.0)),
                        bold=is_bold,
                        italic=is_italic,
                    )
                )
                full_text_parts.append(text)

    combined = " ".join(full_text_parts)
    is_clean_native = len(combined.strip()) >= 30 and not _is_garbled_text(combined)
    return spans, is_clean_native


def get_pdf_page_count(pdf_path: str) -> int:
    with pymupdf.open(pdf_path) as doc:
        return len(doc)


def iter_pdf_pages(
    pdf_path: str,
    dpi: int = 300,
    preclean: bool = True,
    num_workers: Optional[int] = None,
) -> Iterator[LoadedPage]:
    """
    Stream PDF pages into RAM at target DPI without writing temp images to disk.
    Uses a bounded ThreadPoolExecutor with per-thread PyMuPDF handles so both
    PDF rasterization and OpenCV C++ watermark suppression run in parallel on multi-core CPUs.
    """
    total_pages = get_pdf_page_count(pdf_path)
    if total_pages == 0:
        return

    scale = dpi / 72.0
    matrix = pymupdf.Matrix(scale, scale)
    workers = num_workers or min(4, max(1, (os.cpu_count() or 4) // 4))
    max_in_flight = max(workers * 2, 6)

    tls = threading.local()
    opened_docs: List[pymupdf.Document] = []
    docs_lock = threading.Lock()

    def _get_thread_doc() -> pymupdf.Document:
        doc = getattr(tls, "doc", None)
        if doc is None:
            doc = pymupdf.open(pdf_path)
            tls.doc = doc
            with docs_lock:
                opened_docs.append(doc)
        return doc

    def _load_one(page_idx_zero: int) -> LoadedPage:
        doc = _get_thread_doc()
        page = doc.load_page(page_idx_zero)
        pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
        image_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        native_spans, is_native = _extract_clean_spans(page, scale)
        cleaned = suppress_watermark_image(image_rgb) if preclean else None
        return LoadedPage(
            page_number=page_idx_zero + 1,
            width=pix.width,
            height=pix.height,
            image_rgb=image_rgb,
            is_native_text=is_native,
            native_spans=native_spans,
            cleaned_rgb=cleaned,
        )

    try:
        if workers <= 1 or total_pages <= 2:
            for p_idx in range(total_pages):
                yield _load_one(p_idx)
            return

        with ThreadPoolExecutor(max_workers=workers) as pool:
            in_flight: deque[Future[LoadedPage]] = deque()
            next_to_submit = 0

            while next_to_submit < min(total_pages, max_in_flight):
                in_flight.append(pool.submit(_load_one, next_to_submit))
                next_to_submit += 1

            while in_flight:
                ready_page = in_flight.popleft().result()
                if next_to_submit < total_pages:
                    in_flight.append(pool.submit(_load_one, next_to_submit))
                    next_to_submit += 1
                yield ready_page
    finally:
        for d in opened_docs:
            try:
                d.close()
            except Exception:
                pass
