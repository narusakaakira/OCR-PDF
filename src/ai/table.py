from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from rapid_table import RapidTable
from rapid_table.inference_engine.onnxruntime.provider_config import ProviderConfig
from rapid_table.utils.typings import EngineType, RapidTableInput

from src.ai.ocr_text import TextOCR

_ORIG_CUDA_EP_CFG = ProviderConfig.cuda_ep_cfg


def _patched_cuda_ep_cfg(self):
    cfg = _ORIG_CUDA_EP_CFG(self)
    if "gpu_id" in cfg:
        cfg.setdefault("device_id", cfg.pop("gpu_id"))
    cfg["cudnn_conv_algo_search"] = "HEURISTIC"
    return cfg


ProviderConfig.cuda_ep_cfg = _patched_cuda_ep_cfg


class TableRecognizer:
    def __init__(self, text_ocr: Optional[TextOCR] = None, use_cuda: bool = True) -> None:
        self.text_ocr = text_ocr
        self.fallback_warning: Optional[str] = None
        cfg = RapidTableInput(
            engine_type=EngineType.ONNXRUNTIME,
            engine_cfg={"use_cuda": use_cuda},
            use_ocr=True,
        )
        try:
            self.engine = RapidTable(cfg)
        except Exception as exc:
            self.fallback_warning = f"RapidTable khởi tạo CUDA lỗi ({exc}), chuyển về CPU."
            fallback_cfg = RapidTableInput(
                engine_type=EngineType.ONNXRUNTIME,
                engine_cfg={"use_cuda": False},
                use_ocr=True,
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

    def recognize(self, crop_rgb: np.ndarray) -> Optional[str]:
        """Recognize table structure + Vietnamese cell text and return HTML table string."""
        if crop_rgb is None or crop_rgb.size == 0:
            return None
        image_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        ocr_results = None
        if self.text_ocr is not None:
            raw = self.text_ocr.recognize_raw(crop_rgb)
            if not raw:
                return None
            boxes = np.array([item[0] for item in raw], dtype=np.float32)
            txts = tuple(str(item[1]) for item in raw)
            scores = tuple(float(item[2]) for item in raw)
            ocr_results = [(boxes, txts, scores)]

        output = self.engine(image_bgr, ocr_results=ocr_results)
        if not output.pred_htmls:
            return None
        html = output.pred_htmls[0]
        return html.strip() if html else None
