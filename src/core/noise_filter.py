from __future__ import annotations

import re
from typing import List, Tuple

import cv2
import numpy as np

from src.models.ast_schema import LayoutRegion


_PAGE_NUMBER_RE = re.compile(
    r"^(?:trang|page|tr\.|p\.)?\s*[-–—]?\s*(?:\d{1,4}|(?:x{0,3}(?:ix|iv|v?i{1,3}|v)))\s*(?:/\s*\d{1,4})?\s*[-–—]?$",
    re.IGNORECASE,
)

_FOOTER_BOILERPLATE_RE = re.compile(
    r"(?:downloaded\s+by\s+\S+|lomoarcpsd|available\s+free\s+of\s+charge\s+on\s*studocu)",
    re.IGNORECASE,
)

# Labels from DocLayout-YOLO (DocStructBench) that represent structural noise
_NOISE_LABELS = {"abandon", "header", "footer", "page_number"}


def suppress_watermark_image(image_rgb: np.ndarray) -> np.ndarray:
    """
    Suppress very light gray/colored watermark pixels on a white page background
    while keeping dark text, tables, formulas, and charts intact.
    Implemented purely with OpenCV C++ SIMD ops (releases GIL, <35ms/page).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(image_rgb)
    max_c = cv2.max(cv2.max(r, g), b)
    min_c = cv2.min(cv2.min(r, g), b)
    spread = cv2.subtract(max_c, min_c)

    _, mask_light = cv2.threshold(gray, 226, 255, cv2.THRESH_BINARY)
    _, mask_low_sat = cv2.threshold(spread, 31, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.bitwise_and(mask_light, mask_low_sat)
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    return cv2.bitwise_or(image_rgb, mask_rgb)


def is_page_number_text(text: str) -> bool:
    cleaned = text.strip()
    return bool(cleaned) and bool(_PAGE_NUMBER_RE.match(cleaned))


def is_footer_boilerplate_text(text: str, y1: int, page_height: int, bottom_ratio: float = 0.86) -> bool:
    """Match watermark/copyright footer lines strictly near the bottom margin (never touches cover body)."""
    if "lomoarcpsd" in text.lower():
        return True
    if page_height > 0 and y1 < int(page_height * bottom_ratio):
        return False
    return bool(_FOOTER_BOILERPLATE_RE.search(text))


def filter_layout_noise(
    regions: List[LayoutRegion],
    page_height: int,
    header_ratio: float = 0.065,
    footer_ratio: float = 0.085,
) -> List[LayoutRegion]:
    """
    Filter out Header, Footer, Page numbers (DocLayout-YOLO 'abandon' label
    or narrow strips at the extreme top/bottom edges).
    """
    top_limit = int(page_height * header_ratio)
    bottom_limit = int(page_height * (1.0 - footer_ratio))

    filtered: List[LayoutRegion] = []
    for region in regions:
        label = region.label.lower()
        if label in _NOISE_LABELS:
            continue

        x1, y1, x2, y2 = region.bbox
        box_h = y2 - y1
        # Narrow text/unknown strip inside top header or bottom footer margin
        if y2 <= top_limit and box_h < page_height * 0.05:
            continue
        if y1 >= bottom_limit and box_h < page_height * 0.05:
            continue

        filtered.append(region)

    return deduplicate_regions(filtered)


def deduplicate_regions(
    regions: List[LayoutRegion],
    overlap_threshold: float = 0.50,
) -> List[LayoutRegion]:
    """
    Remove overlapping or nested duplicate detections from DocLayout-YOLO.
    Prioritize specialized regions (table, figure, formula) and higher confidence.
    """
    if len(regions) <= 1:
        return regions

    def _priority(r: LayoutRegion) -> Tuple[int, float]:
        lbl = r.label.lower()
        is_special = 1 if ("table" in lbl or "figure" in lbl or "formula" in lbl) else 0
        return (is_special, r.confidence)

    def _area(b: Tuple[int, int, int, int]) -> int:
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    sorted_regs = sorted(regions, key=_priority, reverse=True)
    kept: List[LayoutRegion] = []

    for cand in sorted_regs:
        cx1, cy1, cx2, cy2 = cand.bbox
        c_area = _area(cand.bbox)
        if c_area <= 0:
            continue

        is_dup = False
        for existing in kept:
            ex1, ey1, ex2, ey2 = existing.bbox
            ix1, iy1 = max(cx1, ex1), max(cy1, ey1)
            ix2, iy2 = min(cx2, ex2), min(cy2, ey2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue
            min_area = min(c_area, _area(existing.bbox))
            if min_area > 0 and (inter / min_area) >= overlap_threshold:
                is_dup = True
                break

        if not is_dup:
            kept.append(cand)

    return kept


def sort_reading_order(regions: List[LayoutRegion], page_width: int) -> List[LayoutRegion]:
    """
    Sort regions in natural reading order, supporting single-column and
    two-column academic/report layouts via recursive XY-cut heuristic.
    """
    if len(regions) <= 1:
        return regions

    # Detect whether there is a clear vertical gutter near page center
    mid_x = page_width * 0.5
    left_col: List[LayoutRegion] = []
    right_col: List[LayoutRegion] = []
    spanning: List[LayoutRegion] = []

    for r in regions:
        x1, _, x2, _ = r.bbox
        w = x2 - x1
        if w > page_width * 0.55 or (x1 < mid_x * 0.85 and x2 > mid_x * 1.15):
            spanning.append(r)
        elif x2 <= mid_x + page_width * 0.03:
            left_col.append(r)
        else:
            right_col.append(r)

    # Require real content columns (not just narrow right-aligned equation numbers)
    real_left = [r for r in left_col if (r.bbox[2] - r.bbox[0]) >= page_width * 0.16 and "caption" not in r.label.lower()]
    real_right = [r for r in right_col if (r.bbox[2] - r.bbox[0]) >= page_width * 0.16 and "caption" not in r.label.lower()]

    if len(real_left) >= 2 and len(real_right) >= 2:
        spanning.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        ordered: List[LayoutRegion] = []
        y_cursor = -1

        for span in spanning:
            sy1, sy2 = span.bbox[1], span.bbox[3]
            band_left = sorted(
                [r for r in left_col if y_cursor <= r.bbox[1] < sy1],
                key=lambda r: (r.bbox[1], r.bbox[0]),
            )
            band_right = sorted(
                [r for r in right_col if y_cursor <= r.bbox[1] < sy1],
                key=lambda r: (r.bbox[1], r.bbox[0]),
            )
            ordered.extend(band_left)
            ordered.extend(band_right)
            ordered.append(span)
            y_cursor = sy2

        tail_left = sorted(
            [r for r in left_col if r.bbox[1] >= y_cursor],
            key=lambda r: (r.bbox[1], r.bbox[0]),
        )
        tail_right = sorted(
            [r for r in right_col if r.bbox[1] >= y_cursor],
            key=lambda r: (r.bbox[1], r.bbox[0]),
        )
        ordered.extend(tail_left)
        ordered.extend(tail_right)
        return ordered

    # Default single-column top-to-bottom, left-to-right (with 15px row tolerance)
    return sorted(regions, key=lambda r: (r.bbox[1] // 15, r.bbox[0]))
