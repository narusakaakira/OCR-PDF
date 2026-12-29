from __future__ import annotations

from collections import defaultdict
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import cv2
import numpy as np
import torch


def _ensure_torch_cuda_dlls() -> None:
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.is_dir():
        lib_str = str(torch_lib)
        if lib_str.lower() not in os.environ.get("PATH", "").lower():
            os.environ["PATH"] = lib_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(lib_str)
            except OSError:
                pass


_ensure_torch_cuda_dlls()

import onnxruntime as ort  # noqa: E402
import yaml  # noqa: E402
from rapidocr_onnxruntime import RapidOCR  # noqa: E402
from vietocr.tool.translate import build_model  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIETOCR_DIR = PROJECT_ROOT / "models" / "vietocr"
_VIETOCR_CONFIG_URL = "https://vocr.vn/data/vietocr/config"
_VIETOCR_WEIGHT_URL = "https://vocr.vn/data/vietocr/vgg_seq2seq.pth"
_WIDTH_STEP = 16


class TextOCR:
    """
    Hybrid GPU Text OCR tailored for Vietnamese technical documents:
    1. Text Line Detection: PP-OCRv4_det on ONNX Runtime (CUDAExecutionProvider).
    2. Vietnamese Text Recognition: VietOCR (vgg_seq2seq FP16 on PyTorch CUDA)
       with width-bucketed GPU batch decoding (zero per-token CPU<->GPU sync).
    """

    def __init__(self, use_cuda: bool = True, vietocr_dir: str | Path | None = None) -> None:
        self.use_cuda = use_cuda
        self.vietocr_dir = Path(vietocr_dir) if vietocr_dir else DEFAULT_VIETOCR_DIR
        self.fallback_warnings: List[str] = []

        # 1. Initialize PP-OCRv4 detector with HEURISTIC cuDNN search (avoids ~0.8s exhaustive stall per new crop shape)
        try:
            self.det_engine = RapidOCR(
                det_use_cuda=use_cuda,
                cls_use_cuda=False,
                rec_use_cuda=False,
            )
            if use_cuda:
                self._configure_heuristic_cuda_det()
        except Exception as exc:
            self.fallback_warnings.append(f"PP-OCRv4_det khởi tạo CUDA lỗi ({exc}), chuyển về CPU.")
            self.det_engine = RapidOCR(
                det_use_cuda=False,
                cls_use_cuda=False,
                rec_use_cuda=False,
            )

        det_providers = self._get_det_providers()
        self.det_device = "CUDAExecutionProvider" if "CUDAExecutionProvider" in det_providers else "CPUExecutionProvider"
        if use_cuda and self.det_device != "CUDAExecutionProvider":
            self.fallback_warnings.append("PP-OCRv4_det đang chạy trên CPUExecutionProvider thay vì CUDA.")

        # 2. Initialize VietOCR vgg_seq2seq on PyTorch CUDA FP16
        self._ensure_vietocr_files()
        has_cuda = use_cuda and torch.cuda.is_available()
        self.rec_device = "cuda:0" if has_cuda else "cpu"
        if use_cuda and not has_cuda:
            self.fallback_warnings.append("VietOCR đang chạy trên CPU (PyTorch không thấy CUDA).")

        cfg_path = self.vietocr_dir / "vgg_seq2seq.yml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg: Dict[str, Any] = yaml.safe_load(f)

        cfg["device"] = self.rec_device
        cfg.setdefault("cnn", {})["pretrained"] = False

        self.rec_model, self.vocab = build_model(cfg)
        weight_path = self.vietocr_dir / "vgg_seq2seq.pth"
        state_dict = torch.load(str(weight_path), map_location=self.rec_device, weights_only=False)
        self.rec_model.load_state_dict(state_dict)
        self.use_fp16 = self.rec_device.startswith("cuda")
        if self.use_fp16:
            self.rec_model.half()
        self.rec_model.eval()

        ds_cfg = cfg.get("dataset", {})
        self.img_height = int(ds_cfg.get("image_height", 32))
        self.img_min_w = int(ds_cfg.get("image_min_width", 32))
        # Allow wide full-page technical text lines up to 1280px without horizontal squashing
        self.img_max_w = max(int(ds_cfg.get("image_max_width", 512)), 1280)

    def _configure_heuristic_cuda_det(self) -> None:
        """Rebuild detector ONNX session with HEURISTIC cuDNN search for instant multi-shape inference."""
        infer = getattr(self.det_engine.text_det, "infer", None)
        old_sess = getattr(infer, "session", None)
        if old_sess is None or "CUDAExecutionProvider" not in old_sess.get_providers():
            return
        det_model_path = Path(RapidOCR.__module__.replace(".", "/"))  # fallback unused if _model_path found
        model_file = Path(ort.__file__).parents[1] / "rapidocr_onnxruntime" / "models" / "ch_PP-OCRv4_det_infer.onnx"
        if not model_file.exists():
            return
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ]
        infer.session = ort.InferenceSession(str(model_file), sess_options=so, providers=providers)

    def _get_det_providers(self) -> List[str]:
        try:
            return list(self.det_engine.text_det.infer.session.get_providers())
        except Exception:
            return []

    def _ensure_vietocr_files(self) -> None:
        cfg_path = self.vietocr_dir / "vgg_seq2seq.yml"
        weight_path = self.vietocr_dir / "vgg_seq2seq.pth"
        if cfg_path.exists() and weight_path.exists():
            return

        import requests

        self.vietocr_dir.mkdir(parents=True, exist_ok=True)
        if not cfg_path.exists():
            base = yaml.safe_load(requests.get(f"{_VIETOCR_CONFIG_URL}/base.yml", timeout=30).text)
            seq = yaml.safe_load(requests.get(f"{_VIETOCR_CONFIG_URL}/vgg-seq2seq.yml", timeout=30).text)
            base.update(seq)
            base.setdefault("cnn", {})["pretrained"] = False
            cfg_path.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
        if not weight_path.exists():
            resp = requests.get(_VIETOCR_WEIGHT_URL, timeout=120)
            resp.raise_for_status()
            weight_path.write_bytes(resp.content)

    def _preprocess_line_bgr(self, line_bgr: np.ndarray) -> Optional[Tuple[int, np.ndarray]]:
        if line_bgr is None or line_bgr.size == 0:
            return None
        h, w = line_bgr.shape[:2]
        if h < 2 or w < 2:
            return None

        raw_w = int(round(self.img_height * float(w) / float(h)))
        scaled_w = max(self.img_min_w, min(self.img_max_w, raw_w))
        tier_w = min(
            self.img_max_w,
            max(self.img_min_w, int(math.ceil(scaled_w / float(_WIDTH_STEP)) * _WIDTH_STEP)),
        )

        # Direct aspect-preserving resize to 16px-rounded width (matches VietOCR official process_image without white right-pad hallucination)
        resized_bgr = cv2.resize(line_bgr, (tier_w, self.img_height), interpolation=cv2.INTER_CUBIC)
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        chw = resized_rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        return tier_w, chw

    def _decode_seq2seq_tensor(
        self,
        batch_tensor: torch.Tensor,
        max_seq_len: int = 192,
        sos_token: int = 1,
        eos_token: int = 2,
    ) -> Tuple[List[str], List[float]]:
        """Fast pure-GPU greedy Seq2Seq decoding without per-step CPU sync."""
        bsz = batch_tensor.size(0)
        src = self.rec_model.cnn(batch_tensor)
        hidden, encoder_outputs = self.rec_model.transformer.forward_encoder(src)

        curr_tok = torch.full((bsz,), sos_token, dtype=torch.long, device=batch_tensor.device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=batch_tensor.device)
        token_steps: List[torch.Tensor] = [curr_tok]
        prob_steps: List[torch.Tensor] = []

        decoder = self.rec_model.transformer.decoder
        for _ in range(max_seq_len):
            logits, hidden, _ = decoder(curr_tok, hidden, encoder_outputs)
            probs = torch.softmax(logits.float(), dim=-1)
            max_prob, next_tok = probs.max(dim=-1)
            token_steps.append(next_tok)
            prob_steps.append(max_prob)
            finished |= next_tok == eos_token
            curr_tok = next_tok
            if bool(finished.all()):
                break

        seq_ids = torch.stack(token_steps, dim=1).cpu().tolist()
        texts = [unicodedata.normalize("NFC", s.strip()) for s in self.vocab.batch_decode(seq_ids)]

        if not prob_steps:
            return texts, [0.0] * bsz

        prob_mat = torch.stack(prob_steps, dim=1).cpu().numpy()
        scores: List[float] = []
        for row_ids, row_probs in zip(seq_ids, prob_mat):
            # Tokens after index 0 (sos) up to eos_token
            content_ids = row_ids[1:]
            end_len = content_ids.index(eos_token) if eos_token in content_ids else len(content_ids)
            if end_len <= 0:
                scores.append(0.0)
            else:
                scores.append(float(row_probs[:end_len].mean()))
        return texts, scores

    def _recognize_line_crops_bgr(
        self,
        line_crops_bgr: List[np.ndarray],
        batch_size: int = 48,
    ) -> List[Tuple[str, float]]:
        if not line_crops_bgr:
            return []

        results: List[Tuple[str, float]] = [("", 0.0)] * len(line_crops_bgr)
        buckets: Dict[int, List[np.ndarray]] = defaultdict(list)
        bucket_indices: Dict[int, List[int]] = defaultdict(list)

        for idx, crop_bgr in enumerate(line_crops_bgr):
            prep = self._preprocess_line_bgr(crop_bgr)
            if prep is None:
                continue
            w_key, chw = prep
            buckets[w_key].append(chw)
            bucket_indices[w_key].append(idx)

        target_dtype = torch.float16 if self.use_fp16 else torch.float32

        with torch.inference_mode():
            for w_key, arr_list in buckets.items():
                orig_idxs = bucket_indices[w_key]
                curr_bs = max(1, min(batch_size, len(arr_list)))
                pos = 0
                while pos < len(arr_list):
                    sub_arrs = arr_list[pos : pos + curr_bs]
                    sub_idxs = orig_idxs[pos : pos + curr_bs]
                    try:
                        batch_np = np.stack(sub_arrs, axis=0)
                        batch_t = torch.from_numpy(batch_np).to(
                            device=self.rec_device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        texts, scores = self._decode_seq2seq_tensor(batch_t)
                        for dst_i, txt, sc in zip(sub_idxs, texts, scores):
                            results[dst_i] = (txt, sc)
                        pos += len(sub_arrs)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if curr_bs == 1:
                            pos += 1
                        else:
                            curr_bs = max(1, curr_bs // 2)

        return results

    def _detect_lines_bgr(self, image_bgr: np.ndarray) -> Tuple[List[List[List[float]]], List[np.ndarray]]:
        """Detect text line boxes via PP-OCRv4_det (unclip_ratio=2.0 preserves Vietnamese diacritics)."""
        if image_bgr is None or image_bgr.size == 0:
            return [], []
        boxes, _ = self.det_engine(
            image_bgr,
            use_det=True,
            use_cls=False,
            use_rec=False,
            box_thresh=0.45,
            unclip_ratio=2.0,
        )
        if not boxes:
            h, w = image_bgr.shape[:2]
            if 6 <= h <= 64 and w >= 8:
                full_box = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
                return [full_box], [image_bgr]
            return [], []

        np_boxes = [np.array(b, dtype=np.float32) for b in boxes]
        crops_bgr = self.det_engine.get_crop_img_list(image_bgr, np_boxes)
        return boxes, crops_bgr

    def recognize_raw(self, image_rgb: np.ndarray) -> List[Tuple[Any, str, float]]:
        """Run OCR and return (box, vietnamese_text, score) tuples compatible with RapidTable."""
        if image_rgb is None or image_rgb.size == 0:
            return []
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        boxes, line_crops = self._detect_lines_bgr(image_bgr)
        if not boxes or not line_crops:
            return []

        preds = self._recognize_line_crops_bgr(line_crops, batch_size=48)
        raw_out: List[Tuple[Any, str, float]] = []
        for box, (txt, score) in zip(boxes, preds):
            if txt and score >= 0.30:
                raw_out.append((box, txt, score))
        return raw_out

    @staticmethod
    def _sort_line_items(items: List[Tuple[List[List[float]], str]]) -> List[str]:
        """Sort detected boxes top-to-bottom, grouping boxes whose vertical centers belong to the same text line."""
        if not items:
            return []
        enriched = []
        for box, txt in items:
            ys = [pt[1] for pt in box]
            xs = [pt[0] for pt in box]
            cy = 0.5 * (min(ys) + max(ys))
            h = max(8.0, max(ys) - min(ys))
            enriched.append((cy, min(xs), h, txt))

        enriched.sort(key=lambda x: x[0])
        lines_grouped: List[List[Tuple[float, float, float, str]]] = []
        for item in enriched:
            if not lines_grouped:
                lines_grouped.append([item])
                continue
            prev_line = lines_grouped[-1]
            avg_cy = sum(el[0] for el in prev_line) / len(prev_line)
            avg_h = sum(el[2] for el in prev_line) / len(prev_line)
            if abs(item[0] - avg_cy) <= 0.55 * avg_h:
                prev_line.append(item)
            else:
                lines_grouped.append([item])

        ordered_txts: List[str] = []
        for grp in lines_grouped:
            grp.sort(key=lambda x: x[1])
            ordered_txts.extend(el[3] for el in grp if el[3])
        return ordered_txts

    def recognize_batch(self, crops_rgb: List[np.ndarray], batch_size: int = 48) -> List[str]:
        """
        Detect lines across an entire multi-page window of text regions and decode all lines
        together in width-bucketed GPU batches via VietOCR.
        """
        if not crops_rgb:
            return []

        all_line_crops_bgr: List[np.ndarray] = []
        line_owners: List[Tuple[int, List[List[float]]]] = []

        for region_idx, crop_rgb in enumerate(crops_rgb):
            if crop_rgb is None or crop_rgb.size == 0:
                continue
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            boxes, line_crops = self._detect_lines_bgr(crop_bgr)
            for box, l_crop in zip(boxes, line_crops):
                all_line_crops_bgr.append(l_crop)
                line_owners.append((region_idx, box))

        if not all_line_crops_bgr:
            return [""] * len(crops_rgb)

        preds = self._recognize_line_crops_bgr(all_line_crops_bgr, batch_size=batch_size)
        per_region: Dict[int, List[Tuple[List[List[float]], str]]] = defaultdict(list)

        for (region_idx, box), (txt, score) in zip(line_owners, preds):
            if txt and score >= 0.30:
                per_region[region_idx].append((box, txt))

        final_texts: List[str] = []
        for region_idx in range(len(crops_rgb)):
            items = per_region.get(region_idx)
            if not items:
                final_texts.append("")
                continue
            final_texts.append(" ".join(self._sort_line_items(items)))
        return final_texts

    def recognize_text(self, image_rgb: np.ndarray) -> str:
        return self.recognize_batch([image_rgb])[0]
