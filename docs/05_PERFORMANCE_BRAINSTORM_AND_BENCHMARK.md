# 05. Chẩn đoán Hiệu năng, So sánh Công nghệ OCR & Chốt Phương án Nâng cấp (Option B)

> **Ngày cập nhật:** 29/12/2026  
> **Cấu hình mục tiêu thực tế:**
> - **CPU:** 13th Gen Intel Core i7-13700F (16 nhân / 24 luồng, xung boost ~4.71–5.2 GHz)
> - **GPU:** NVIDIA GeForce RTX 3050 (6 GB VRAM, kiến trúc Ampere, Tensor Cores FP16/BF16, băng thông 192 GB/s)
> - **RAM:** 32 GB
> - **OS / Runtime:** Windows 11, Python `3.12.14` (`.venv`), `torch==2.6.0+cu124`, `onnxruntime-gpu==1.23.2`

---

## 1. Chẩn đoán nguyên nhân xử lý PDF 181 trang ăn 100% CPU (GPU chỉ ~7%)

Khi xử lý tài liệu kỹ thuật dày (~181 trang, nhiều công thức toán và hình vẽ), Task Manager ghi nhận **CPU full 100% trên toàn bộ 24 luồng** trong khi **GPU RTX 3050 chỉ dao động ~5–7%**. Kết quả profiling thực tế trên từng chặng của pipeline (`src/pipeline.py`) chỉ ra **4 nguyên nhân gốc rễ**:

### 1.1. Thủ phạm số 1 (~85–95% thời gian): `rapid_latex_ocr` (`pix2tex`) bị khóa cứng trên CPU & lỗi kiến trúc đồ thị ONNX
- Trong `src/ai/formula.py`, `FormulaRecognizer` sử dụng `LaTeXOCR()` từ thư viện `rapid_latex_ocr`.
- Bên trong `rapid_latex_ocr/utils_load.py` (`OrtInferSession.__init__`), thư viện **hardcode `EP_list = [("CPUExecutionProvider", ...)]`** cho cả 3 model (`image_resizer.onnx`, `encoder.onnx`, `decoder.onnx`), bỏ qua hoàn toàn GPU RTX 3050.
- `OrtInferSession` để mặc định `intra_op_num_threads = 0` và `allow_spinning = 1`, khiến ONNX Runtime mở thread pool spin-wait chiếm trọn **24 luồng CPU** của i7-13700F.
- Bộ giải mã Transformer (`rapid_latex_ocr/models.py`) chạy vòng lặp tự hồi quy (autoregressive) từng token **tối đa `max_seq_len = 512` bước không có KV-cache**. Khi gặp công thức nhiễu gây lặp token (hallucination), CPU phải chạy đủ 512 lượt suy luận Transformer rồi mới bị hàm `_clean_latex` loại bỏ.
- Do `ConversionPipeline.convert()` xử lý tuần tự từng trang trên 1 luồng consumer duy nhất, toàn bộ thời gian CPU gồng giải mã công thức thì **GPU RTX 3050 đứng chờ hoàn toàn**.

**Số liệu đo thực tế trên máy (trang tài liệu kỹ thuật *Lý thuyết mạch*):**
- `PyMuPDF` render 250 DPI: `~0.028s / trang`
- `suppress_watermark_image` (NumPy trên CPU): `~0.229s – 0.560s / trang`
- `DocLayout-YOLO` (FP16 trên RTX 3050): `~0.05s – 0.212s / trang`
- `FormulaRecognizer` (`rapid_latex_ocr` trên CPU): **`4.4s – 27.04s / trang`** *(riêng 2 khối công thức bị lặp token ngốn `27.04s` full 100% CPU)*.

### 1.2. Thử nghiệm ép `rapid_latex_ocr` sang CUDA: Ngõ cụt kiến trúc
Khi thử monkey-patch `OrtInferSession` của `rapid_latex_ocr` sang `CUDAExecutionProvider` trên RTX 3050:
- **VRAM toàn hệ thống mới chỉ dùng `2.51 GB / 6.00 GB`** (còn trống `3.49 GB`).
- Tuy nhiên, thời gian xử lý vẫn kẹt ở **`19.19s – 21.57s / trang`** vì đồ thị `decoder.onnx` xuất từ `torch.jit` cũ không có KV-cache và bị ONNX Runtime chèn **`4 Memcpy nodes`** ngay giữa đồ thị, gây nghẽn cổ chai copy tensor qua lại `CPU RAM ↔ PCIe ↔ GPU` ở mỗi bước trong hàng trăm vòng lặp Python/NumPy.
- **Kết luận:** Không thể vá `rapid_latex_ocr`; bắt buộc thay bằng model nhận diện công thức thế hệ mới chạy native PyTorch FP16/BF16 có **KV-cache** và **batching**.

### 1.3. Chưa có Dynamic Batching thực sự & Lỗi ẩn từ điển Tiếng Trung trên bản Scan
- **Thiếu Batching thật:** `src/pipeline.py` đang lặp `for region in ordered:` và gọi lẻ từng ảnh crop vào `TextOCR` và `FormulaRecognizer` (các hàm `recognize_batch` chỉ là list comprehension tuần tự và chưa được gọi). Với trang scan có ~18 khối văn bản, việc gọi lẻ 18 lần cả 3 chặng `RapidOCR` tốn `~4.89s/trang` cùng tải tiền xử lý OpenCV cao trên CPU.
- **Lỗi ẩn ngôn ngữ OCR trên PDF Scan:** `rapidocr_onnxruntime` mặc định nạp `ch_PP-OCRv4_rec_infer.onnx` (từ điển Tiếng Trung + Tiếng Anh ASCII, **không có nguyên âm dấu tiếng Việt**). Các trang PDF digital đọc đúng tiếng Việt là nhờ fast-path `PyMuPDF`, nhưng khi gặp PDF scan tiếng Việt thì chữ bị mất dấu hoặc nhận nhầm.
- **Xung đột gói tiềm ẩn trong `.venv`:** Trong `.venv` đang cài song song cả `onnxruntime==1.32.0` (CPU) và `onnxruntime-gpu==1.23.2`, cộng với khối `try...except` fallback âm thầm về CPU trong `ocr_text.py` và `table.py` mà không cảnh báo ra UI.

### 1.4. Tiền xử lý Watermark NumPy trên luồng chính & Subprocess `Pandoc`
- `suppress_watermark_image` tính `image_rgb.max(axis=2) - image_rgb.min(axis=2)` bằng NumPy thuần tạo nhiều mảng tạm ~20–25 MB/trang ngay trên luồng consumer của GPU (~0.23–0.56s CPU/trang).
- Ở bước dựng `.docx`, mỗi công thức bị `LaTeXOCR` sinh lỗi cú pháp khiến `latex2mathml` thất bại đều kích hoạt `subprocess.run(["pandoc", ...])` mở tiến trình mới và ghi/đọc file `.docx` tạm trên ổ cứng.

---

## 2. So sánh các Công nghệ OCR trên cấu hình `i7-13700F + RTX 3050 (6 GB VRAM) + 32 GB RAM`

Với trần phần cứng **6 GB VRAM** (loại các VLM lớn 7B như `olmOCR-7B`, `Qwen2.5-VL-7B` vốn cần 12–24 GB VRAM; đồng thời trên Windows gốc chưa hỗ trợ chính thức `vLLM`), dưới đây là bảng đối chiếu 5 hướng kiến trúc khả thi nhất:

| Tiêu chí | 1. Dự án hiện tại | 2. **IBM Docling** (Phương án A) | 3. **Marker / Surya** | 4. **MinerU** (`magic-pdf`) | 5. **Hybrid Nâng cấp** (Phương án B - CHỐT) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tổ hợp Model** | `DocLayout-YOLO` + `RapidOCR (ch)` + `SLANet-plus` + `rapid_latex_ocr` | `Heron Layout` + `TableFormer` + `CodeFormula` / `Granite-Docling-258M` | `Surya Layout` + `Surya OCR` + `Texify` (Math) | `DocLayout-YOLO` + `UniMERNet` + `RapidTable` + `PaddleOCR` | `DocLayout-YOLO` (FP16 batch) + `PP-OCRv4_det` + **`VietOCR`** + **`UniMERNet-Small`** + `SLANet-plus` |
| **VRAM đỉnh (trên 6 GB)** | ~2.5 GB *(nghẽn CPU 100%)* | ~2.5 – 4.5 GB | ~3.8 – 5.2 GB | ~4.8 – 5.8 GB *(sát trần, dễ OOM khi tăng batch)* | **~2.8 – 3.8 GB** *(dư >2 GB an toàn cho batching)* |
| **Tốc độ PDF Hybrid (Text + Toán)** | 5 – 27s / trang *(181 trang: ~25–60 phút)* | ~0.4 – 0.9s / trang *(181 trang: ~1.5–2.8 phút)* | ~0.35 – 0.8s / trang *(181 trang: ~1.2–2.5 phút)* | ~0.6 – 1.3s / trang *(181 trang: ~2–4 phút)* | **~0.25 – 0.55s / trang** *(181 trang: **~45–100 giây**)* |
| **Tốc độ PDF Scan 100%** | 6 – 30s / trang | ~1.0 – 1.8s / trang *(181 trang: ~3–5.5 phút)* | ~0.9 – 1.6s / trang *(181 trang: ~2.7–4.8 phút)* | ~1.2 – 2.2s / trang *(181 trang: ~3.6–6.5 phút)* | **~0.8 – 1.4s / trang** *(181 trang: **~2.4–4.2 phút**)* |
| **OCR Tiếng Việt (Scan)** | Kém *(từ điển Trung/Anh)* | Khá *(EasyOCR/Tesseract `vi` chậm hơn)* | Tốt | Trung bình – Khá | **Xuất sắc** *(`VietOCR` chuyên biệt dấu tiếng Việt)* |
| **Công thức Toán Kỹ thuật** | Yếu & chậm | Khá *(thiên về tài liệu doanh nghiệp/IT)* | Rất tốt (`Texify`) | **Đỉnh nhất** (`UniMERNet`) | **Đỉnh nhất** (`UniMERNet` BF16/FP16 + KV-cache) |
| **Bảng biểu phức tạp** | Khá (`SLANet-plus`) | **Đỉnh nhất (`TableFormer`)** | Trung bình – Khá | Rất tốt | Khá – Rất tốt (`SLANet-plus` + `VietOCR`) |
| **Xuất `.docx` + Equation OMML** | **Có sẵn** | **Không** *(chỉ xuất MD / JSON / HTML)* | **Không** *(chỉ xuất MD / JSON / HTML)* | **Không** *(chỉ xuất MD / JSON)* | **Có sẵn** *(giữ nguyên bộ Builder & OMML hiện tại)* |
| **Giấy phép (License)** | MIT / Apache-2.0 | MIT | GPL-3.0 + RAIL-M *(hạn chế thương mại)* | AGPL / OpenRAIL | **MIT / Apache-2.0** |

---

## 3. Trần hiệu năng vật lý (Hardware Ceiling) trên `i7-13700F + RTX 3050 6GB + 32GB RAM`

Dựa trên năng lực tính toán thực tế của RTX 3050 (~73 TFLOPS Tensor FP16/BF16, băng thông 192 GB/s, 6 GB VRAM) kết hợp 16 nhân / 24 luồng của i7-13700F và bộ đệm 32 GB RAM:

1. **Tài liệu kỹ thuật Digital/Hybrid (có text layer + nhiều công thức toán + hình vẽ, cỡ 181 trang):**
   - **Trần tối đa đạt được:** `~0.25 – 0.55 giây/trang` (`1.8 – 4.0 trang/giây`), tổng thời gian cho **181 trang đạt ~45 – 100 giây** (nhanh hơn hiện tại **15–30 lần**).
2. **Tài liệu kỹ thuật PDF Scan 100% (mọi đoạn tiếng Việt, bảng biểu, công thức đều là ảnh, cỡ 181 trang):**
   - **Trần tối đa đạt được:** `~0.8 – 1.4 giây/trang` (`0.7 – 1.25 trang/giây`), tổng thời gian cho **181 trang đạt ~2.4 – 4.2 phút**.
   - *Giới hạn vật lý:* Không thể xuống dưới ~0.5s/trang cho PDF scan dày chữ & toán trên RTX 3050 do băng thông VRAM 192 GB/s và dung lượng 6 GB VRAM phải chia sẻ đồng thời cho 4 mạng (Layout + Text Detector + Seq2Seq Tiếng Việt cho ~35 dòng/trang + Autoregressive Math Decoder).
3. **Tài liệu PDF văn bản thuần có text layer (ít/không có công thức & bảng):**
   - **Trần tối đa đạt được:** `~0.04 – 0.08 giây/trang` (`12 – 25 trang/giây` → **181 trang xong trong ~7 – 15 giây**).

---

## 4. Quyết định kiến trúc: Chốt Phương án B (Nâng cấp Hybrid Pipeline hiện tại)

### Lý do chọn Phương án B thay vì chuyển sang Docling (Phương án A):
1. **Đúng trọng tâm Tài liệu kỹ thuật & Toán học:** `UniMERNet` (`wanderkid/unimernet_small` / `unimernet_tiny` chạy `bfloat16`/`float16` trên PyTorch 2.6 CUDA) vượt trội hơn hẳn `CodeFormula` của Docling trên ma trận nhiều dòng, tích phân tầng, ký hiệu mạch điện và vật lý.
2. **Chuẩn xác Tiếng Việt bản Scan:** Kết hợp `PP-OCRv4_det` (bắt khung dòng chữ siêu nhanh trên CUDA) với `VietOCR` (`vgg_seq2seq` / `vgg_transformer` FP16 trên CUDA) giải quyết triệt để bài toán dấu tiếng Việt mà không làm nặng VRAM (~150–200 MB).
3. **Làm chủ hoàn toàn 6 GB VRAM & tận dụng 13700F + 32 GB RAM:** Giữ trọn cơ chế lọc Watermark/Header/Footer, Fast-path vector `PyMuPDF`, và điều phối **Windowed Multi-Page Batching** (gom 4–8 trang/cửa sổ để batch YOLO, batch `UniMERNet`, batch `VietOCR`).
4. **Bảo toàn 100% bộ xuất `.docx` + Equation OMML & Giao diện Desktop:** Không phải gánh dependency khổng lồ của Docling hay viết tầng dịch ngược từ `DoclingDocument`, giữ nguyên toàn bộ `DocxBuilder`, `MdBuilder`, `math_converter` và `MainWindow` (`PySide6`).
