from __future__ import annotations

from dataclasses import dataclass
import html as html_lib
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.ai.ocr_text import TextOCR, _ensure_torch_cuda_dlls

_ensure_torch_cuda_dlls()

from rapid_table import RapidTable  # noqa: E402
from rapid_table.inference_engine.onnxruntime.provider_config import ProviderConfig  # noqa: E402
from rapid_table.utils.typings import EngineType, RapidTableInput  # noqa: E402

_ORIG_CUDA_EP_CFG = ProviderConfig.cuda_ep_cfg


def _patched_cuda_ep_cfg(self):
    cfg = _ORIG_CUDA_EP_CFG(self)
    if "gpu_id" in cfg:
        cfg.setdefault("device_id", cfg.pop("gpu_id"))
    cfg["cudnn_conv_algo_search"] = "HEURISTIC"
    return cfg


ProviderConfig.cuda_ep_cfg = _patched_cuda_ep_cfg


@dataclass
class TableCellSpec:
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) inside table crop


class TableRecognizer:
    def __init__(self, text_ocr: Optional[TextOCR] = None, use_cuda: bool = True) -> None:
        self.text_ocr = text_ocr
        self.fallback_warning: Optional[str] = None
        cfg = RapidTableInput(
            engine_type=EngineType.ONNXRUNTIME,
            engine_cfg={"use_cuda": use_cuda},
            use_ocr=False,
        )
        try:
            self.engine = RapidTable(cfg)
        except Exception as exc:
            self.fallback_warning = f"RapidTable khởi tạo CUDA lỗi ({exc}), chuyển về CPU."
            fallback_cfg = RapidTableInput(
                engine_type=EngineType.ONNXRUNTIME,
                engine_cfg={"use_cuda": False},
                use_ocr=False,
            )
            self.engine = RapidTable(fallback_cfg)

        providers = self._get_providers()
        self.active_provider = (
            "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers else "CPUExecutionProvider"
        )
        if use_cuda and self.active_provider != "CUDAExecutionProvider" and not self.fallback_warning:
            self.fallback_warning = "RapidTable đang chạy trên CPUExecutionProvider thay vì CUDA."

    def _get_providers(self) -> List[str]:
        try:
            for val in vars(self.engine.table_structure).values():
                if hasattr(val, "session"):
                    return list(val.session.get_providers())
        except Exception:
            pass
        return []

    def detect_cells(self, crop_rgb: np.ndarray) -> List[TableCellSpec]:
        """Run SLANet-plus structure recognition to obtain cell bounding boxes and row/col spans."""
        if crop_rgb is None or crop_rgb.size == 0:
            return []
        h, w = crop_rgb.shape[:2]
        image_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        output = self.engine(image_bgr)
        if output.cell_bboxes is None or output.logic_points is None:
            return []

        bboxes_arr = np.asarray(output.cell_bboxes)
        logic_arr = np.asarray(output.logic_points)
        if bboxes_arr.ndim == 3 and len(bboxes_arr) > 0:
            bboxes_arr = bboxes_arr[0]
        if logic_arr.ndim == 3 and len(logic_arr) > 0:
            logic_arr = logic_arr[0]
        if bboxes_arr.size == 0 or logic_arr.size == 0 or len(bboxes_arr) != len(logic_arr):
            return []

        cells: List[TableCellSpec] = []
        for poly, logic in zip(bboxes_arr, logic_arr):
            if len(poly) >= 8:
                xs = poly[0::2]
                ys = poly[1::2]
                x1, y1, x2, y2 = int(round(float(xs.min()))), int(round(float(ys.min()))), int(round(float(xs.max()))), int(round(float(ys.max())))
            elif len(poly) >= 4:
                x1, y1, x2, y2 = [int(round(float(v))) for v in poly[:4]]
            else:
                continue
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))
            r0, r1, c0, c1 = [max(0, int(v)) for v in logic[:4]]
            if r1 < r0:
                r1 = r0
            if c1 < c0:
                c1 = c0
            cells.append(TableCellSpec(row_start=r0, row_end=r1, col_start=c0, col_end=c1, bbox=(x1, y1, x2, y2)))

        cells.sort(key=lambda c: (c.row_start, c.col_start))
        return cells

    @staticmethod
    def build_html_table(cells_with_html: Sequence[Tuple[TableCellSpec, str]]) -> Optional[str]:
        """Assemble valid HTML <table> preserving rowspan/colspan and filtering empty ghost rows."""
        if not cells_with_html:
            return None

        max_row = max(spec.row_end for spec, _ in cells_with_html)
        max_col = max(spec.col_end for spec, _ in cells_with_html)
        num_rows = max_row + 1
        num_cols = max_col + 1
        if num_rows <= 0 or num_cols <= 0:
            return None

        by_start: dict[Tuple[int, int], Tuple[TableCellSpec, str]] = {}
        for spec, content_html in cells_with_html:
            key = (spec.row_start, spec.col_start)
            if key not in by_start:
                by_start[key] = (spec, content_html)

        occupied: set[Tuple[int, int]] = set()
        tr_list: List[str] = []
        for r in range(num_rows):
            td_parts: List[str] = []
            row_has_signal = False
            for c in range(num_cols):
                if (r, c) in occupied:
                    row_has_signal = True
                    continue
                entry = by_start.get((r, c))
                if entry is None:
                    td_parts.append("<td></td>")
                    continue
                spec, inner_html = entry
                rspan = spec.row_end - spec.row_start + 1
                cspan = spec.col_end - spec.col_start + 1
                for dr in range(rspan):
                    for dc in range(cspan):
                        occupied.add((r + dr, c + dc))
                if inner_html.strip() or rspan > 1:
                    row_has_signal = True
                attrs = []
                if rspan > 1:
                    attrs.append(f'rowspan="{rspan}"')
                if cspan > 1:
                    attrs.append(f'colspan="{cspan}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""
                tag = "th" if r == 0 else "td"
                td_parts.append(f"<{tag}{attr_str}>{inner_html}</{tag}>")
            if row_has_signal:
                tr_list.append("<tr>" + "".join(td_parts) + "</tr>")

        if not tr_list:
            return None
        return "<table>" + "".join(tr_list) + "</table>"

    def recognize(self, crop_rgb: np.ndarray) -> Optional[str]:
        """Standalone OCR table recognition fallback when no page AST/native spans are supplied."""
        if crop_rgb is None or crop_rgb.size == 0:
            return None
        cells = self.detect_cells(crop_rgb)
        if not cells:
            return None
        if self.text_ocr is None:
            return self.build_html_table([(c, "") for c in cells])

        crops: List[np.ndarray] = []
        valid_idxs: List[int] = []
        for idx, cell in enumerate(cells):
            x1, y1, x2, y2 = cell.bbox
            # Trim 2px grid border so table lines do not confuse line detector
            ix1, iy1 = min(x2 - 1, x1 + 2), min(y2 - 1, y1 + 2)
            ix2, iy2 = max(ix1 + 1, x2 - 2), max(iy1 + 1, y2 - 2)
            sub = crop_rgb[iy1:iy2, ix1:ix2]
            if sub.size > 0 and float((cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY) < 200).mean()) >= 0.002:
                crops.append(sub)
                valid_idxs.append(idx)

        texts = [""] * len(cells)
        if crops:
            ocr_out = self.text_ocr.recognize_batch(crops)
            for dst_i, txt in zip(valid_idxs, ocr_out):
                texts[dst_i] = html_lib.escape(txt.strip())

        return self.build_html_table(list(zip(cells, texts)))
