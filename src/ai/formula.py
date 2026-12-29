from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import resize as tv_resize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIMERNET_DIR = PROJECT_ROOT / "models" / "unimernet_small"
DEFAULT_UNIMERNET_REPO = "wanderkid/unimernet_small"
_INPUT_SIZE = (192, 672)  # (height, width)


def _bootstrap_unimernet_submodules() -> None:
    """
    Import only unimernet.models.unimernet without triggering unimernet/__init__.py,
    which otherwise imports heavy training-only dataset builders.
    """
    if "unimernet.models.unimernet.encoder_decoder" in sys.modules:
        return
    spec = importlib.util.find_spec("unimernet")
    if spec is None or spec.origin is None:
        raise ImportError("Package 'unimernet' is not installed in the current environment.")
    u_root = Path(spec.origin).parent
    for mod_name, rel in (
        ("unimernet", ""),
        ("unimernet.models", "models"),
        ("unimernet.models.unimernet", "models/unimernet"),
    ):
        if mod_name not in sys.modules:
            pkg = types.ModuleType(mod_name)
            pkg.__path__ = [str(u_root / rel)]  # type: ignore[attr-defined]
            sys.modules[mod_name] = pkg


class FormulaRecognizer:
    """
    GPU-accelerated technical formula recognizer powered by UniMERNet-Small
    (BF16/FP16 + KV-cache + True Tensor Batching on CUDA).
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | None = None,
        max_seq_len: int = 256,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_UNIMERNET_DIR
        self._ensure_weights()

        _bootstrap_unimernet_submodules()
        from unimernet.models.unimernet.encoder_decoder import DonutEncoderDecoder, DonutTokenizer

        has_cuda = torch.cuda.is_available()
        self.active_device = device or ("cuda:0" if has_cuda else "cpu")
        self.fallback_warning: Optional[str] = None
        if not self.active_device.startswith("cuda"):
            self.fallback_warning = "UniMERNet đang chạy trên CPU (không tìm thấy CUDA GPU)."

        if self.active_device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.max_seq_len = max_seq_len
        with contextlib.redirect_stdout(io.StringIO()):
            self.tokenizer = DonutTokenizer(str(self.model_dir))
            self.net = DonutEncoderDecoder(
                str(self.model_dir),
                num_tokens=len(self.tokenizer),
                bos_token_id=self.tokenizer.bos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        weight_file = self.model_dir / "unimernet_small.pth"
        ckpt = torch.load(str(weight_file), map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("model", ckpt)
        cleaned_sd = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in raw_sd.items()
        }
        self.net.load_state_dict(cleaned_sd, strict=True)
        self.net.to(self.active_device, dtype=self.dtype)
        self.net.eval()

    def _ensure_weights(self) -> None:
        weight_file = self.model_dir / "unimernet_small.pth"
        if weight_file.exists():
            return
        from huggingface_hub import snapshot_download

        self.model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=DEFAULT_UNIMERNET_REPO, local_dir=str(self.model_dir))

    @staticmethod
    def _preprocess_crop(crop_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Replicate UniMERNet FormulaImageEvalProcessor (crop margins -> resize/pad 192x672 -> norm)."""
        if crop_rgb is None or crop_rgb.size == 0:
            return None
        h0, w0 = crop_rgb.shape[:2]
        if h0 < 4 or w0 < 4:
            return None

        gray_u8 = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        min_v, max_v, _, _ = cv2.minMaxLoc(gray_u8)
        if max_v > min_v:
            stretched = ((gray_u8.astype(np.float32) - min_v) * (255.0 / (max_v - min_v)))
            fg_mask = (stretched < 200.0).astype(np.uint8) * 255
            coords = cv2.findNonZero(fg_mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                if w > 1 and h > 1:
                    crop_rgb = crop_rgb[y : y + h, x : x + w]

        pil_img = Image.fromarray(crop_rgb)
        if pil_img.width == 0 or pil_img.height == 0:
            return None

        target_h, target_w = _INPUT_SIZE
        pil_img = tv_resize(pil_img, min(_INPUT_SIZE))
        pil_img.thumbnail((target_w, target_h))

        delta_w = target_w - pil_img.width
        delta_h = target_h - pil_img.height
        pad_w = delta_w // 2
        pad_h = delta_h // 2
        padded = ImageOps.expand(pil_img, (pad_w, pad_h, delta_w - pad_w, delta_h - pad_h), fill=0)

        padded_gray = cv2.cvtColor(np.asarray(padded), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        norm = (padded_gray - 0.7931) / 0.1738
        return norm[np.newaxis, :, :]  # (1, 192, 672)

    def recognize_batch(self, crops: List[np.ndarray], batch_size: int = 16) -> List[str]:
        """Run complexity-sorted batched GPU inference with KV-cache and automatic CUDA OOM splitting."""
        if not crops:
            return []

        results = [""] * len(crops)
        prepared_items: List[Tuple[float, int, np.ndarray]] = []

        for idx, crop in enumerate(crops):
            arr = self._preprocess_crop(crop)
            if arr is not None:
                # Estimate visual token complexity by dark foreground density so short formulas finish fast together
                ink_score = float((arr < 0.0).sum())
                prepared_items.append((ink_score, idx, arr))

        if not prepared_items:
            return results

        prepared_items.sort(key=lambda item: item[0])
        valid_indices = [item[1] for item in prepared_items]
        valid_tensors = [item[2] for item in prepared_items]

        curr_bs = max(1, min(batch_size, len(valid_tensors)))
        pos = 0
        with torch.inference_mode():
            while pos < len(valid_tensors):
                chunk_np = np.stack(valid_tensors[pos : pos + curr_bs], axis=0)
                try:
                    pixel_values = torch.from_numpy(chunk_np).to(
                        device=self.active_device,
                        dtype=self.dtype,
                        non_blocking=True,
                    )
                    if pixel_values.shape[1] == 1:
                        pixel_values = pixel_values.repeat(1, 3, 1, 1)

                    gen_ids = self.net.model.generate(
                        pixel_values=pixel_values,
                        max_new_tokens=self.max_seq_len,
                        decoder_start_token_id=self.tokenizer.bos_token_id,
                        do_sample=False,
                        use_cache=True,
                    )
                    decoded = self.tokenizer.token2str(gen_ids[:, 1:])
                    for offset, raw_latex in enumerate(decoded):
                        results[valid_indices[pos + offset]] = self._clean_latex(raw_latex)
                    pos += len(chunk_np)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if curr_bs == 1:
                        # Skip single pathological crop rather than crashing whole document
                        pos += 1
                    else:
                        curr_bs = max(1, curr_bs // 2)

        return results

    def recognize(self, crop_rgb: np.ndarray) -> str:
        """Recognize a single math formula crop and return cleaned LaTeX string."""
        return self.recognize_batch([crop_rgb], batch_size=1)[0]

    @staticmethod
    def _clean_latex(latex: str) -> str:
        text = (latex or "").strip()
        for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
            if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
                text = text[len(left) : -len(right)].strip()
        # Reject degenerate hallucinated repetitions
        if len(text) > 220 and (
            text.count(r"\hat") > 12
            or text.count(r"\bf") > 12
            or text.count(r"\mathrm") > 16
        ):
            return ""
        return text
