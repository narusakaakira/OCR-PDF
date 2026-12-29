from __future__ import annotations

import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from src.models.ast_schema import LayoutRegion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR / ".yolo_config"))

from doclayout_yolo import YOLOv10  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402


DEFAULT_REPO_ID = "juliozhao/DocLayout-YOLO-DocStructBench"
DEFAULT_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.pt"


class LayoutAnalyzer:
    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if model_path is None:
            local_weight = MODELS_DIR / DEFAULT_FILENAME
            if not local_weight.exists():
                downloaded = hf_hub_download(
                    repo_id=DEFAULT_REPO_ID,
                    filename=DEFAULT_FILENAME,
                    local_dir=str(MODELS_DIR),
                )
                model_path = Path(downloaded)
            else:
                model_path = local_weight

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_half = self.device.startswith("cuda")
        self.conf_threshold = conf_threshold
        self.model = YOLOv10(str(model_path))

    @staticmethod
    def _parse_result(res) -> List[LayoutRegion]:
        regions: List[LayoutRegion] = []
        names = res.names
        for box in res.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            regions.append(
                LayoutRegion(
                    label=str(names.get(cls_id, str(cls_id))),
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                )
            )
        return regions

    def predict_batch(
        self,
        images_rgb: List[np.ndarray],
        imgsz: int = 1024,
        batch_size: int = 8,
    ) -> List[List[LayoutRegion]]:
        if not images_rgb:
            return []

        images_bgr = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in images_rgb]
        all_regions: List[List[LayoutRegion]] = []

        curr_bs = max(1, min(batch_size, len(images_bgr)))
        idx = 0
        while idx < len(images_bgr):
            chunk = images_bgr[idx : idx + curr_bs]
            try:
                results = self.model.predict(
                    chunk,
                    imgsz=imgsz,
                    conf=self.conf_threshold,
                    device=self.device,
                    half=self.use_half,
                    batch=len(chunk),
                    verbose=False,
                )
                for res in results:
                    all_regions.append(self._parse_result(res))
                idx += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if curr_bs == 1:
                    raise
                curr_bs = max(1, curr_bs // 2)

        return all_regions

    def predict(self, image_rgb: np.ndarray, imgsz: int = 1024) -> List[LayoutRegion]:
        batch_out = self.predict_batch([image_rgb], imgsz=imgsz, batch_size=1)
        return batch_out[0] if batch_out else []
