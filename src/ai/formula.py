from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import re
import sys
import types
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from src.builders.math_converter import normalize_latex_for_rendering

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIMERNET_BASE_DIR = PROJECT_ROOT / "models" / "unimernet_base"
DEFAULT_UNIMERNET_SMALL_DIR = PROJECT_ROOT / "models" / "unimernet_small"
DEFAULT_UNIMERNET_BASE_REPO = "wanderkid/unimernet_base"
DEFAULT_UNIMERNET_SMALL_REPO = "wanderkid/unimernet_small"
_INPUT_SIZE = (192, 672)  # (height, width)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SPACED_FUNC_RE = re.compile(
    r"(?<!\\)\b(c\s+o\s+s|s\s+i\s+n|t\s+a\s+n|l\s+o\s+g|l\s+i\s+m|m\s+a\s+x|m\s+i\s+n|e\s+x\s+p)\b"
)
_ARRAY_FULL_RE = re.compile(
    r"^\\begin\{array\}\s*\{[^{}]*\}(.*)\\end\{array\}$",
    re.DOTALL,
)
_OUTER_LATEX_SPACE_RE = re.compile(
    r"^(?:\\qquad|\\quad|\\!|\\,|\\;|\\:|\\\s|\s)+|(?:\\qquad|\\quad|\\!|\\,|\\;|\\:|\\\s|\s)+$"
)
_PURE_SPACING_RE = re.compile(r"^(?:\\qquad|\\quad|\\!|\\,|\\;|\\:|\\\s|\s)*$")
_EMPTY_BRACES_RE = re.compile(r"^[\s{}]*(?:\\(?:qquad|quad|!|,|;|:|\s)[\s{}]*)*$")


def _split_top_level_array_cells(body: str) -> List[str]:
    """Split an array body by top-level '&' and '\\\\' while respecting brace/env nesting."""
    cells: List[str] = []
    buf: List[str] = []
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "\\":
            if i + 1 < n and body[i + 1] == "\\" and depth == 0:
                cells.append("".join(buf))
                buf = []
                i += 2
                continue
            buf.append(ch)
            if i + 1 < n:
                buf.append(body[i + 1])
                i += 2
            else:
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        elif ch == "&" and depth == 0:
            cells.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf))
    return cells


def _strip_outer_brace_pair(s: str) -> str:
    cur = _OUTER_LATEX_SPACE_RE.sub("", s).strip()
    while cur.startswith("{") and cur.endswith("}"):
        depth = 0
        wrapped = True
        for idx, ch in enumerate(cur):
            if ch == "\\":
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and idx < len(cur) - 1:
                    wrapped = False
                    break
        if not wrapped or depth != 0:
            break
        inner = _OUTER_LATEX_SPACE_RE.sub("", cur[1:-1]).strip()
        if not inner:
            return ""
        cur = inner
    return cur


def _unwrap_redundant_array(text: str) -> str:
    """Unwrap padding \\begin{array}...\\end{array} wrappers containing only one non-empty cell."""
    cur = text
    for _ in range(3):
        m = _ARRAY_FULL_RE.match(cur)
        if not m:
            break
        cells = _split_top_level_array_cells(m.group(1))
        non_empty = [c for c in cells if not _EMPTY_BRACES_RE.match(c)]
        if len(non_empty) != 1:
            break
        cand = _strip_outer_brace_pair(non_empty[0])
        if not cand or cand.count("{") != cand.count("}"):
            break
        cur = cand
    return cur


def _deduplicate_repeated_formula(text: str) -> str:
    """Collapse accidental duplicate emission like 'A \\qquad A' into 'A'."""
    parts = re.split(r"\s*(?:\\qquad|\\quad)\s*", text.strip())
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) == 2 and parts[0] == parts[1]:
        return parts[0]
    return text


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


def _find_weight_file(folder: Path) -> Optional[Path]:
    if not folder.is_dir():
        return None
    for pattern in ("pytorch_model.pth", "unimernet*.pth", "*.pth", "pytorch_model.bin"):
        matches = sorted(folder.glob(pattern))
        if matches:
            return matches[0]
    return None


class FormulaRecognizer:
    """
    GPU-accelerated technical formula recognizer powered by UniMERNet Base
    (BF16/FP16 + KV-cache + 3-Tier Dynamic Token Batching + Perceptual RAM Cache).
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | None = None,
        max_seq_len: int = 1024,
    ) -> None:
        self.fallback_warning: Optional[str] = None
        self.model_dir, weight_file = self._resolve_weights(model_dir)
        self.model_variant = self.model_dir.name

        _bootstrap_unimernet_submodules()
        from unimernet.models.unimernet.encoder_decoder import DonutEncoderDecoder, DonutTokenizer

        has_cuda = torch.cuda.is_available()
        self.active_device = device or ("cuda:0" if has_cuda else "cpu")
        if not self.active_device.startswith("cuda"):
            self.fallback_warning = "UniMERNet đang chạy trên CPU (không tìm thấy CUDA GPU)."

        if self.active_device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.max_seq_len = max_seq_len
        self._cache: Dict[bytes, str] = {}

        with contextlib.redirect_stdout(io.StringIO()):
            self.tokenizer = DonutTokenizer(str(self.model_dir))
            self.net = DonutEncoderDecoder(
                str(self.model_dir),
                num_tokens=len(self.tokenizer),
                bos_token_id=self.tokenizer.bos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        ckpt = torch.load(str(weight_file), map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("model", ckpt)
        cleaned_sd = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in raw_sd.items()
        }
        self.net.load_state_dict(cleaned_sd, strict=True)
        self.net.to(self.active_device, dtype=self.dtype)
        self.net.eval()

    def _resolve_weights(self, custom_dir: str | Path | None) -> Tuple[Path, Path]:
        if custom_dir is not None:
            target = Path(custom_dir)
            wf = _find_weight_file(target)
            if wf is not None:
                return target, wf

        base_wf = _find_weight_file(DEFAULT_UNIMERNET_BASE_DIR)
        if base_wf is not None:
            return DEFAULT_UNIMERNET_BASE_DIR, base_wf

        # Attempt one-time download of wanderkid/unimernet_base; fallback offline to unimernet_small
        try:
            from huggingface_hub import snapshot_download

            DEFAULT_UNIMERNET_BASE_DIR.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=DEFAULT_UNIMERNET_BASE_REPO, local_dir=str(DEFAULT_UNIMERNET_BASE_DIR))
            base_wf = _find_weight_file(DEFAULT_UNIMERNET_BASE_DIR)
            if base_wf is not None:
                return DEFAULT_UNIMERNET_BASE_DIR, base_wf
        except Exception as exc:
            small_wf = _find_weight_file(DEFAULT_UNIMERNET_SMALL_DIR)
            if small_wf is not None:
                self.fallback_warning = (
                    f"Không tải được unimernet_base ({exc}); dùng bản offline unimernet_small."
                )
                return DEFAULT_UNIMERNET_SMALL_DIR, small_wf

        from huggingface_hub import snapshot_download

        DEFAULT_UNIMERNET_SMALL_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=DEFAULT_UNIMERNET_SMALL_REPO, local_dir=str(DEFAULT_UNIMERNET_SMALL_DIR))
        small_wf = _find_weight_file(DEFAULT_UNIMERNET_SMALL_DIR)
        if small_wf is None:
            raise FileNotFoundError("Không tìm thấy trọng số UniMERNet trong thư mục models/.")
        return DEFAULT_UNIMERNET_SMALL_DIR, small_wf

    @staticmethod
    def _preprocess_crop(crop_rgb: np.ndarray) -> Optional[Tuple[bytes, int, int, np.ndarray]]:
        """
        Match UniMERNet VariableDonutImageProcessor:
        tight ink crop + 8px safe white margin -> aspect-preserving resize (capped upscale for tiny inline glyphs)
        -> white pad (255) to 192x672 -> RGB ImageNet normalization.
        Returns (cache_key, ink_h, ink_w, chw_float32_array).
        """
        if crop_rgb is None or crop_rgb.size == 0:
            return None
        h0, w0 = crop_rgb.shape[:2]
        if h0 < 4 or w0 < 4:
            return None

        gray_u8 = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        min_v, max_v, _, _ = cv2.minMaxLoc(gray_u8)
        if max_v <= min_v or min_v > 235:
            return None

        stretched = (gray_u8.astype(np.float32) - float(min_v)) * (255.0 / float(max_v - min_v))
        fg_mask = (stretched < 205.0).astype(np.uint8) * 255
        coords = cv2.findNonZero(fg_mask)
        if coords is None:
            return None

        x, y, ink_w, ink_h = cv2.boundingRect(coords)
        if ink_w < 2 or ink_h < 2:
            return None
        tight_rgb = crop_rgb[y : y + ink_h, x : x + ink_w]
        tight_gray = gray_u8[y : y + ink_h, x : x + ink_w]

        # Collision-safe perceptual hash key for repeated vector PDF symbols (x(t), \delta[n], \omega_0, ...)
        thumb_w = min(ink_w, 96)
        thumb_h = min(ink_h, 32)
        thumb = (cv2.resize(tight_gray, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA) // 8).tobytes()
        cache_key = hashlib.blake2b(
            thumb + ink_h.to_bytes(2, "little", signed=False) + ink_w.to_bytes(2, "little", signed=False),
            digest_size=16,
        ).digest()

        # Safe 8px white margin prevents top/bottom integral limits and piecewise rows from touching canvas border
        margin = 8
        framed_rgb = cv2.copyMakeBorder(
            tight_rgb,
            margin,
            margin,
            margin,
            margin,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

        target_h, target_w = _INPUT_SIZE
        fh, fw = framed_rgb.shape[:2]
        # Give tiny 1-2 char glyphs (e.g. 'k', 'A') enough pixel area for 4x4 Swin patches while keeping lines natural
        max_up = 2.65 if (ink_w < 48 and ink_h < 52) else 1.85
        scale = min(float(target_w) / float(fw), float(target_h) / float(fh), max_up)
        new_w = max(1, min(target_w, int(round(fw * scale))))
        new_h = max(1, min(target_h, int(round(fh * scale))))

        pil_img = Image.fromarray(framed_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
        delta_w = target_w - new_w
        delta_h = target_h - new_h
        pad_w = delta_w // 2
        pad_h = delta_h // 2
        padded = ImageOps.expand(
            pil_img,
            (pad_w, pad_h, delta_w - pad_w, delta_h - pad_h),
            fill=(255, 255, 255),
        )

        rgb_f32 = np.asarray(padded, dtype=np.float32) * (1.0 / 255.0)
        norm_chw = ((rgb_f32 - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)
        return cache_key, ink_h, ink_w, norm_chw

    def _tier_for_crop(self, ink_h: int, ink_w: int, base_batch_size: int) -> Tuple[int, int, int]:
        """
        Return (tier_id, max_new_tokens, tier_batch_size) so short inline tokens decode in big fast batches
        while multi-line matrices/piecewise equations get full 1024-token budget without truncation.
        """
        if ink_h <= 62 and ink_w <= 280:
            return 0, min(88, self.max_seq_len), max(base_batch_size, 32)
        if ink_h < 140 and (ink_h * ink_w) < 75000:
            return 1, min(288, self.max_seq_len), max(1, base_batch_size)
        return 2, self.max_seq_len, max(1, min(base_batch_size, 8))

    def recognize_batch(self, crops: List[np.ndarray], batch_size: int = 16) -> List[str]:
        """Run cached, 3-tier dynamic-token batched GPU inference with KV-cache and OOM splitting."""
        if not crops:
            return []

        results = [""] * len(crops)
        # Group uncached unique keys by tier so identical symbols in the same window are decoded only once
        pending_by_key: Dict[bytes, Tuple[int, int, np.ndarray, List[int]]] = {}

        for idx, crop in enumerate(crops):
            prep = self._preprocess_crop(crop)
            if prep is None:
                continue
            cache_key, ink_h, ink_w, chw = prep
            cached_val = self._cache.get(cache_key)
            if cached_val is not None:
                results[idx] = cached_val
                continue
            existing = pending_by_key.get(cache_key)
            if existing is not None:
                existing[3].append(idx)
            else:
                pending_by_key[cache_key] = (ink_h, ink_w, chw, [idx])

        if not pending_by_key:
            return results

        tiers: Dict[int, List[Tuple[int, bytes, np.ndarray, List[int], int, int]]] = {0: [], 1: [], 2: []}
        for c_key, (ink_h, ink_w, chw, dst_indices) in pending_by_key.items():
            tier_id, tier_tokens, tier_bs = self._tier_for_crop(ink_h, ink_w, batch_size)
            tiers[tier_id].append((ink_h * ink_w, c_key, chw, dst_indices, tier_tokens, tier_bs))

        with torch.inference_mode():
            for tier_id in (0, 1, 2):
                items = tiers[tier_id]
                if not items:
                    continue
                items.sort(key=lambda x: x[0])
                tier_max_tokens = items[0][4]
                curr_bs = max(1, min(items[0][5], len(items)))
                pos = 0
                while pos < len(items):
                    sub = items[pos : pos + curr_bs]
                    chunk_np = np.stack([it[2] for it in sub], axis=0)
                    try:
                        pixel_values = torch.from_numpy(chunk_np).to(
                            device=self.active_device,
                            dtype=self.dtype,
                            non_blocking=True,
                        )
                        gen_ids = self.net.model.generate(
                            pixel_values=pixel_values,
                            max_new_tokens=tier_max_tokens,
                            decoder_start_token_id=self.tokenizer.bos_token_id,
                            do_sample=False,
                            use_cache=True,
                        )
                        decoded = self.tokenizer.token2str(gen_ids[:, 1:])
                        for (_, c_key, _, dst_indices, _, _), raw_latex in zip(sub, decoded):
                            cleaned = self._clean_latex(raw_latex)
                            self._cache[c_key] = cleaned
                            for dst_i in dst_indices:
                                results[dst_i] = cleaned
                        pos += len(sub)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if curr_bs == 1:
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

        text = normalize_latex_for_rendering(text)
        text = _SPACED_FUNC_RE.sub(lambda m: "\\" + re.sub(r"\s+", "", m.group(1)), text)

        # Unwrap padding \begin{array}...\end{array} wrappers (even with empty rows or \qquad)
        text = _unwrap_redundant_array(text)

        # Unwrap outer \boxed{...} caused by residual table cell borders
        if text.startswith(r"\boxed") and text.endswith("}"):
            inner = text[len(r"\boxed") :].strip()
            if inner.startswith("{") and inner.endswith("}"):
                cand_b = inner[1:-1].strip()
                if cand_b.count("{") == cand_b.count("}"):
                    text = cand_b

        text = _OUTER_LATEX_SPACE_RE.sub("", text).strip()
        text = _deduplicate_repeated_formula(text)
        if not text or _PURE_SPACING_RE.match(text):
            return ""

        # Reject degenerate hallucinated repetitions
        if len(text) > 260 and (
            text.count(r"\hat") > 14
            or text.count(r"\bf") > 14
            or text.count(r"\mathrm") > 20
            or text.count(r"\overbrace") > 4
        ):
            return ""
        return text
