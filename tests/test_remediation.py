from __future__ import annotations

from src.ai.formula import FormulaRecognizer
from src.builders.math_converter import latex_to_omml, normalize_latex_for_rendering
from src.builders.md_builder import _escape_paragraph_lines, _spans_to_markdown
from src.core.noise_filter import is_footer_boilerplate_text, is_page_number_text
from src.core.pdf_loader import NativeTextSpan
from src.models.ast_schema import BlockType, InlineSpan
from src.pipeline import (
    _build_spans_and_inline_tasks,
    _is_false_positive_formula_region,
    _refine_block_heading,
    _split_trailing_vietnamese_from_formula,
)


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

    # 5. UniMERNet LaTeX cleanup (\operatorname* -> \lim, multi-row padding array unwrap, macro strip, dedup)
    assert normalize_latex_for_rendering(r"E = \operatorname* { l i m } _ { T \to \infty } x") == r"E = \lim _ { T \to \infty } x"
    assert FormulaRecognizer._clean_latex(r"\begin{array} { r l } { x ( t ) } & { { } } \end{array}") == "x ( t )"
    assert FormulaRecognizer._clean_latex(r"\begin{array} { l l l } { } & { \cos \Omega_0 n } \\ { } & { } & { } \end{array}") == r"\cos \Omega_0 n"
    assert FormulaRecognizer._clean_latex(r"\ensuremath k \boldmath \omega") == r"k \omega"
    assert FormulaRecognizer._clean_latex(r"\delta ( t ) \qquad \delta ( t )") == r"\delta ( t )"

    # 6. Invalid OMML guard (reject empty base script that renders as □ in Word)
    assert latex_to_omml(r"\left\{ _0 ^1 t > 0 \right.", display=True) is None

    # 7. False-positive Vietnamese formula & trailing Vietnamese split
    vn_list = [
        NativeTextSpan("+ Đảo ngược thời gian của ", (100, 100, 500, 130), 12.0, origin_y=124.0),
        NativeTextSpan("w2", (510, 100, 550, 130), 12.0, origin_y=124.0, needs_math_ocr=True),
    ]
    assert _is_false_positive_formula_region(vn_list)
    trail_spans = [
        NativeTextSpan("m/N", (100, 200, 220, 240), 12.0, origin_y=225.0, needs_math_ocr=True),
        NativeTextSpan("với ", (400, 205, 450, 235), 12.0, origin_y=225.0),
        NativeTextSpan("m", (455, 205, 480, 235), 12.0, origin_y=225.0, needs_math_ocr=True),
        NativeTextSpan(" = số nguyên dương", (485, 205, 750, 235), 12.0, origin_y=225.0),
    ]
    split_res = _split_trailing_vietnamese_from_formula(trail_spans, (90, 195, 760, 245))
    assert split_res is not None and split_res[0][2] < 400 and len(split_res[1]) == 3


if __name__ == "__main__":
    run_checks()
    print("All remediation checks passed.")
