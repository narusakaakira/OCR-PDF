from __future__ import annotations

from src.ai.formula import FormulaRecognizer
from src.builders.math_converter import normalize_latex_for_rendering
from src.builders.md_builder import _escape_paragraph_lines, _spans_to_markdown
from src.core.noise_filter import is_footer_boilerplate_text, is_page_number_text
from src.core.pdf_loader import NativeTextSpan
from src.models.ast_schema import BlockType, InlineSpan
from src.pipeline import _build_spans_and_inline_tasks, _refine_block_heading


def run_checks() -> None:
    # 1. Footer filter preserves cover top/body while stripping bottom watermark & Roman page numbers
    assert is_page_number_text("xiii")
    assert is_page_number_text("15")
    assert not is_footer_boilerplate_text("This document is available free of charge on studocu", y1=300, page_height=3000)
    assert is_footer_boilerplate_text("Downloaded by user@vnu.edu.vn", y1=2750, page_height=3000)
    assert is_footer_boilerplate_text("lOMoARcPSD|20649517", y1=0, page_height=3000)

    # 2. Heading hierarchy fixes 15.96pt float rounding, nested numbering H1..H4, and equation captions
    ch_span = [NativeTextSpan("CHƯƠNG 1: KHÁI QUÁT", (100, 100, 800, 150), 15.96, bold=True, origin_y=140.0)]
    btype, lvl = _refine_block_heading(BlockType.HEADING, [InlineSpan("CHƯƠNG 1: KHÁI QUÁT", bold=True)], ch_span)
    assert (btype, lvl) == (BlockType.HEADING, 1)

    s2_span = [NativeTextSpan("1.1 TÍN HIỆU", (100, 200, 500, 240), 12.0, bold=True, origin_y=232.0)]
    btype, lvl = _refine_block_heading(BlockType.PARAGRAPH, [InlineSpan("1.1 TÍN HIỆU", bold=True)], s2_span)
    assert (btype, lvl) == (BlockType.HEADING, 2)

    s4_span = [NativeTextSpan("1.1.2.1 Tín hiệu liên tục", (100, 300, 600, 340), 12.96, bold=True, italic=True, origin_y=332.0)]
    btype, lvl = _refine_block_heading(BlockType.HEADING, [InlineSpan("1.1.2.1 Tín hiệu liên tục", bold=True)], s4_span)
    assert (btype, lvl) == (BlockType.HEADING, 4)

    eq_cap = [NativeTextSpan("(7.33)", (1800, 500, 1920, 540), 13.0, origin_y=530.0)]
    btype, _ = _refine_block_heading(BlockType.HEADING, [InlineSpan("(7.33)")], eq_cap)
    assert btype == BlockType.CAPTION

    # 3. TOC lines keep hard line breaks instead of collapsing into one horizontal paragraph
    toc_spans = [
        NativeTextSpan("1.1.1 Khái niệm ........... 1", (100, 100, 1400, 135), 12.0, origin_y=130.0),
        NativeTextSpan("1.1.2 Phân loại ........... 2", (100, 160, 1400, 195), 12.0, origin_y=190.0),
    ]
    merged = _build_spans_and_inline_tasks(toc_spans, (100, 100, 1420, 200), BlockType.PARAGRAPH, None, 3000, None)
    assert "\n" in "".join(s.text for s in merged)

    # 4. Markdown bold trimming & leading '#' paragraph escaping
    md_bold = _spans_to_markdown([InlineSpan("LỜI NÓI ĐẦU ", bold=True)])
    assert md_bold == "**LỜI NÓI ĐẦU**"
    escaped = _escape_paragraph_lines("# với f là tần số Nyquist")
    assert escaped.startswith(r"\# ")

    # 5. UniMERNet LaTeX cleanup (\operatorname* -> \lim, single-cell padding array unwrap)
    assert normalize_latex_for_rendering(r"E = \operatorname* { l i m } _ { T \to \infty } x") == r"E = \lim _ { T \to \infty } x"
    assert FormulaRecognizer._clean_latex(r"\begin{array} { r l } { x ( t ) } & { { } } \end{array}") == "x ( t )"


if __name__ == "__main__":
    run_checks()
    print("All remediation checks passed.")
