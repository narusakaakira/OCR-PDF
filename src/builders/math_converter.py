from __future__ import annotations

from functools import lru_cache
import io
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import latex2mathml.converter
from lxml import etree

_OPNAME_RE = re.compile(
    r"\\operatorname\*?\s*\{\s*([A-Za-z](?:\s*[A-Za-z]){1,7})\s*\}"
)
_STRIP_MACROS_RE = re.compile(
    r"\\(?:ensuremath|boldmath|normalfont|allowdisplaybreaks|hfill|intercalmoon|textcent)\b\s*"
)
_TEXTBF_RE = re.compile(r"\\textbf\s*\{\s*([^{}]+?)\s*\}")
_TEXTIT_RE = re.compile(r"\\textit\s*\{\s*([^{}]+?)\s*\}")
_BIG_DELIM_RE = re.compile(r"\\(?:[Bb]igg?)\s*([{}|().\[\]]|\\[{}|])")
_MML_LEAK_RE = re.compile(r"\\[A-Za-z]+|\\[{}|]")
_KNOWN_OPS = {
    "lim": r"\lim",
    "max": r"\max",
    "min": r"\min",
    "sup": r"\sup",
    "inf": r"\inf",
    "sin": r"\sin",
    "cos": r"\cos",
    "tan": r"\tan",
    "cot": r"\cot",
    "log": r"\log",
    "ln": r"\ln",
    "exp": r"\exp",
    "det": r"\det",
    "arg": r"\arg",
    "gcd": r"\gcd",
}


def normalize_latex_for_rendering(latex: str) -> str:
    """Normalize UniMERNet operatorname* and stray formatting macros into standard LaTeX for XSLT & KaTeX."""
    if not latex:
        return ""

    def _repl(m: re.Match) -> str:
        compact = re.sub(r"\s+", "", m.group(1))
        return _KNOWN_OPS.get(compact.lower(), rf"\mathrm{{{compact}}}")

    out = latex.strip()
    out = _STRIP_MACROS_RE.sub("", out)
    out = _TEXTBF_RE.sub(r"\\mathbf{\1}", out)
    out = _TEXTIT_RE.sub(r"\1", out)
    out = _BIG_DELIM_RE.sub(r"\1", out)
    out = out.replace(r"\bbk", r"\mathbf{k}").replace(r"\vline", r"\mid")
    out = _OPNAME_RE.sub(_repl, out)
    return out.strip()

_MML2OMML_CANDIDATES = [
    r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL",
]

_PANDOC_CANDIDATES = [
    "pandoc",
    r"C:\Program Files\Pandoc\pandoc.exe",
    str(Path.home() / "AppData" / "Local" / "Pandoc" / "pandoc.exe"),
]

_OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_XSLT_TRANSFORM: Optional[etree.XSLT] = None


def _resolve_pandoc() -> Optional[str]:
    for cand in _PANDOC_CANDIDATES:
        found = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if found:
            return found
    return None


def _get_xslt() -> Optional[etree.XSLT]:
    global _XSLT_TRANSFORM
    if _XSLT_TRANSFORM is not None:
        return _XSLT_TRANSFORM
    for candidate in _MML2OMML_CANDIDATES:
        if Path(candidate).exists():
            xslt_doc = etree.parse(candidate)
            _XSLT_TRANSFORM = etree.XSLT(xslt_doc)
            return _XSLT_TRANSFORM
    return None


def _has_invalid_omml(omml: etree._Element) -> bool:
    """Reject OMML with empty script bases (renders as □ in Word) or leaked raw LaTeX commands."""
    for sub_tag in ("sSub", "sSup", "sSubSup"):
        for node in omml.findall(f".//{{{_OMML_NS}}}{sub_tag}"):
            base = node.find(f"{{{_OMML_NS}}}e")
            if base is not None and not "".join(base.itertext()).strip():
                return True
    for mt in omml.findall(f".//{{{_OMML_NS}}}t"):
        if mt.text and _MML_LEAK_RE.search(mt.text):
            return True
    return False


def _latex_to_omml_via_xslt(latex: str) -> Optional[etree._Element]:
    transform = _get_xslt()
    if transform is None:
        return None
    mathml_str = latex2mathml.converter.convert(latex)
    if _MML_LEAK_RE.search(mathml_str):
        return None
    mathml_doc = etree.fromstring(mathml_str.encode("utf-8"))
    omml_doc = transform(mathml_doc)
    root = omml_doc.getroot()
    if root is None or _has_invalid_omml(root):
        return None
    return root


def _latex_to_omml_via_pandoc(latex: str, display: bool = True) -> Optional[etree._Element]:
    pandoc_bin = _resolve_pandoc()
    if not pandoc_bin:
        return None
    wrapped = f"$${latex}$$" if display else f"${latex}$"
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [pandoc_bin, "--from=latex", "--to=docx", "-o", tmp_path],
            input=wrapped.encode("utf-8"),
            capture_output=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        with zipfile.ZipFile(tmp_path, "r") as zf:
            doc_xml = zf.read("word/document.xml")
        root = etree.fromstring(doc_xml)
        omath = root.find(f".//{{{_OMML_NS}}}oMath")
        if omath is not None:
            return omath
    except Exception:
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return None


def _has_balanced_braces(latex: str) -> bool:
    """Fast syntax guard (<0.02ms) to skip spawning Pandoc on broken LaTeX strings."""
    depth = 0
    escaped = False
    for ch in latex:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


@lru_cache(maxsize=512)
def _cached_omml_bytes(cleaned: str, display: bool) -> Optional[bytes]:
    if not _has_balanced_braces(cleaned):
        return None

    try:
        omml = _latex_to_omml_via_xslt(cleaned)
        if omml is not None:
            return etree.tostring(omml)
    except Exception:
        pass

    omml = _latex_to_omml_via_pandoc(cleaned, display=display)
    if omml is not None and _has_invalid_omml(omml):
        return None
    return etree.tostring(omml) if omml is not None else None


def latex_to_omml(latex: str, display: bool = True) -> Optional[etree._Element]:
    """
    Convert a LaTeX math string to a fresh Word OMML (<m:oMath>) XML element.
    Fast path uses LRU cache + in-memory latex2mathml + Microsoft MML2OMML.XSL (<1ms);
    only falls back to Pandoc when braces are balanced.
    """
    cleaned = normalize_latex_for_rendering(latex or "")
    if not cleaned:
        return None

    xml_bytes = _cached_omml_bytes(cleaned, display)
    if xml_bytes is None:
        return None
    return etree.fromstring(xml_bytes)
