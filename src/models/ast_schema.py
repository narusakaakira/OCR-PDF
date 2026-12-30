from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FORMULA_BLOCK = "formula_block"
    FIGURE = "figure"
    CAPTION = "caption"


@dataclass
class LayoutRegion:
    """Raw layout detection output before noise filtering and extraction."""

    label: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) at rendered DPI
    confidence: float


@dataclass
class InlineSpan:
    text: str = ""
    is_formula: bool = False
    latex: Optional[str] = None
    bold: bool = False
    italic: bool = False
    fallback_text: Optional[str] = None


@dataclass
class ContentBlock:
    block_type: BlockType
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in rendered page pixels
    reading_order: int
    heading_level: int = 0
    spans: List[InlineSpan] = field(default_factory=list)
    html_table: Optional[str] = None
    latex: Optional[str] = None
    image_bytes: Optional[bytes] = None  # PNG bytes (300 DPI) for FIGURE or fallback
    equation_number: Optional[str] = None


@dataclass
class PageAST:
    page_number: int
    width: int
    height: int
    is_native_text: bool
    blocks: List[ContentBlock] = field(default_factory=list)


@dataclass
class DocumentAST:
    source_path: str
    total_pages: int
    pages: List[PageAST] = field(default_factory=list)
