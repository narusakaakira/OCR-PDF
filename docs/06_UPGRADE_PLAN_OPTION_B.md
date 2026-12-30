# 06. Kế hoạch Triển khai Nâng cấp Hiệu năng & Độ chính xác (Phương án B)

> **Trạng thái:** Đã hoàn thành triển khai (Tiếp tục tinh chỉnh độ chính xác chuyên sâu tại `07_INCIDENT_INVESTIGATION_AND_REMEDIATION_PLAN.md`)  
> **Mục tiêu:** Đưa toàn bộ tải AI nặng từ CPU sang GPU **RTX 3050 (6 GB VRAM)** với cơ chế **KV-cache + Multi-Page Dynamic Batching**, kết hợp đa luồng trên **i7-13700F (24 luồng) + 32 GB RAM**, nâng chuẩn nhận diện **Toán kỹ thuật (`UniMERNet`)** và **Tiếng Việt Scan (`VietOCR`)**, kéo thời gian xử lý file 181 trang từ ~25–60 phút xuống **~45–110 giây** (Hybrid) hoặc **~2.5–4.2 phút** (Scan 100%).

---

## 1. Tổng quan Phạm vi Thay đổi

### Giữ nguyên (Không đập bỏ)
- Giao diện người dùng `PySide6` (`src/ui/main_window.py`) & CLI (`main.py`).
- Cấu trúc dữ liệu cốt lõi `DocumentAST`, `PageAST`, `ContentBlock`, `InlineSpan` (`src/models/ast_schema.py`).
- Bộ dựng Word `.docx` có bảng merge cell + Equation OMML (`src/builders/docx_builder.py`) và bộ dựng Markdown (`src/builders/md_builder.py`).
- Thuật toán lọc nhiễu bố cục Header/Footer/Số trang và sắp xếp thứ tự đọc 2 cột (`src/core/noise_filter.py`).

### Nâng cấp & Thay thế (6 hạng mục)
1. **Dọn sạch môi trường `.venv` & cài đặt gói cho Phương án B.**
2. **Thay `rapid_latex_ocr` bằng `UniMERNet` (`wanderkid/unimernet_small` BF16/FP16 + KV-cache + True Tensor Batching) trong `src/ai/formula.py`.**
3. **Nâng cấp `src/ai/ocr_text.py` sang kiến trúc Hybrid `PP-OCRv4_det (CUDA)` + `VietOCR (vgg_seq2seq FP16 CUDA, Batching)` + kiểm tra minh bạch GPU Provider.**
4. **Tối ưu C++ OpenCV cho `suppress_watermark_image` và đẩy tiền xử lý trang sang đa luồng Producer trên `i7-13700F` (`src/core/noise_filter.py`, `src/core/pdf_loader.py`).**
5. **Nâng cấp `LayoutAnalyzer.predict_batch` (`src/ai/layout.py`) và thiết kế lại `ConversionPipeline` theo mô hình Windowed Multi-Page Batching (`src/pipeline.py`).**
6. **Tối ưu chốt chặn cú pháp LaTeX trước khi gọi `Pandoc` fallback (`src/builders/math_converter.py`).**

---

## 2. Chi tiết Kế hoạch Thực hiện Từng Giai đoạn (Phases)

### Phase 1: Chuẩn hóa môi trường `.venv` & Quản lý Trọng số Local (`models/`)
1. **Xử lý xung đột ONNX Runtime & OpenCV trong `.venv`:**
   - Gỡ gói `onnxruntime` thuần CPU (`1.32.0`) và `rapid-latex-ocr` để tránh ghi đè DLL của `onnxruntime-gpu==1.23.2`; giữ lại duy nhất `onnxruntime-gpu` tương thích CUDA 12.4 / cuDNN 9 từ `torch==2.6.0+cu124`.
2. **Cài đặt thư viện cho `UniMERNet` & `VietOCR`:**
   - Cài `transformers`, `accelerate`, `safetensors`, `sentencepiece` (nếu thiếu) để nạp trực tiếp `wanderkid/unimernet_small` trên PyTorch 2.6.
   - Cài `vietocr` (hoặc nạp kiến trúc `vgg_seq2seq` nhẹ trực tiếp trên `torch`/`torchvision` với bản vá `weights_only=False` tương thích PyTorch 2.6, không kéo theo dependency cũ xung đột với Python 3.12).
3. **Quản lý cache model local:**
   - Lưu/cache trọng số `unimernet_small` (~773 MB) và `vietocr_vgg_seq2seq.pth` (~85 MB) gọn trong thư mục `models/` của dự án để lần sau chạy **100% Offline** đúng yêu cầu PRD.

### Phase 2: Thay thế Engine Công thức Toán sang `UniMERNet` GPU (`src/ai/formula.py`)
1. Viết lại `FormulaRecognizer`:
   - Nạp `wanderkid/unimernet_small` lên `cuda:0` ở độ chính xác `torch.bfloat16` (Ampere RTX 3050 hỗ trợ phần cứng `bfloat16`, chống tràn số `NaN` tốt hơn `float16` khi giải mã chuỗi dài).
   - Bật KV-cache (`use_cache=True`), giới hạn hợp lý `max_new_tokens=192` và cơ chế dừng/lọc lặp token sớm.
2. Triển khai **True Tensor Batching** trong `recognize_batch(crops: List[np.ndarray], batch_size: int = 16) -> List[str]`:
   - Gom tất cả ảnh công thức của nhiều trang, tiền xử lý song song sang tensor batch `(B, C, H, W)` và gọi `model.generate()` **1 lần duy nhất cho mỗi lô 16 công thức** bên trong `torch.inference_mode()`.
   - Tích hợp cơ chế an toàn VRAM: nếu gặp trang quá dày công thức gây `torch.cuda.OutOfMemoryError`, tự động hạ `batch_size` xuống `4` → `1`, gọi `torch.cuda.empty_cache()` và chạy lại không làm đứt job.

### Phase 3: Nâng cấp OCR Tiếng Việt Scan (`PP-OCRv4_det` + `VietOCR` Batching) & Minh bạch hóa GPU (`src/ai/ocr_text.py`, `src/ai/table.py`)
1. **Kiến trúc 2 tầng trong `TextOCR`:**
   - **Tầng 1 — Text Detection (`PP-OCRv4_det` trên ONNX Runtime CUDA):** Chỉ dùng module `text_det` của `RapidOCR` để phát hiện nhanh tọa độ các dòng chữ trong vùng ảnh crop (bỏ qua `ch_PP-OCRv4_rec` tiếng Trung).
   - **Tầng 2 — Vietnamese Line Recognition (`VietOCR vgg_seq2seq` FP16 trên PyTorch CUDA):**
     - Cắt các dòng chữ theo polygon/bbox từ bước Detection, gom các dòng có tỷ lệ khung hình gần nhau (bucketing theo chiều rộng) thành **batch 32–64 dòng** đẩy qua `VietOCR` trên GPU một lượt.
     - Đảm bảo cả `recognize_batch(crops)` (cho đoạn văn/tiêu đề scan) và `recognize_raw(crop)` (trả về `(box, text, score)` cấp cho `TableRecognizer`) đều trả về **tiếng Việt có dấu chuẩn NFC**.
2. **Xóa bỏ "Silent CPU Fallback":**
   - Kiểm tra trực tiếp `session.get_providers()` của ONNX Runtime và `torch.cuda.is_available()`. Nếu bất kỳ model nào không vào được `CUDAExecutionProvider` / `cuda:0`, ghi rõ dòng `[CẢNH BÁO]` lên khung Log UI để người dùng biết ngay thay vì báo giả là đang chạy trên RTX 3050.

### Phase 4: Tối ưu Tiền xử lý Đa luồng trên `i7-13700F` (`src/core/noise_filter.py`, `src/core/pdf_loader.py`)
1. **Tối ưu `suppress_watermark_image`:**
   - Thay phép tính NumPy chậm `image_rgb.max(axis=2) - image_rgb.min(axis=2)` (tốn ~0.23–0.56s/trang và cấp phát nhiều mảng tạm) bằng chuỗi toán tử OpenCV C++ vector hóa (`cv2.cvtColor`, `cv2.split`, `cv2.max`, `cv2.min`, `cv2.subtract` kết hợp in-place masking), rút thời gian xuống **< 20–35ms/trang**.
2. **Đẩy khử Watermark về tầng Producer song song:**
   - Thêm trường `cleaned_rgb: Optional[np.ndarray]` vào `LoadedPage`.
   - Trong `ConversionPipeline`, sử dụng `concurrent.futures.ThreadPoolExecutor` (4–6 luồng song song, do `PyMuPDF` và `OpenCV` đều nhả GIL ở tầng C++) để render trang + trích xuất `native_spans` + khử watermark sẵn trong hàng đợi RAM (`maxsize = 12 trang`, chỉ chiếm ~300 MB trên 32 GB RAM), giúp luồng GPU không tốn 1 mili-giây nào chờ CPU tiền xử lý ảnh.

### Phase 5: Điều phối Windowed Multi-Page Batching trên GPU (`src/ai/layout.py`, `src/pipeline.py`)
1. **Batch Layout Detection (`src/ai/layout.py`):**
   - Bổ sung `LayoutAnalyzer.predict_batch(images_rgb: List[np.ndarray], imgsz: int = 1024, batch_size: int = 8) -> List[List[LayoutRegion]]` truyền danh sách ảnh BGR trực tiếp vào `YOLOv10.predict(..., half=True, device=self.device)` để Tensor Cores xử lý 4–8 trang trong 1 lượt.
2. **Windowed Batch Pipeline (`src/pipeline.py`):**
   - Thay vì xử lý lẻ từng trang từ đầu đến cuối (`_process_single_page`), luồng chính lấy mỗi nhịp một cửa sổ **`W = 8 trang`** từ `page_queue`:
     - **Bước A:** Gọi `layout_analyzer.predict_batch()` cho cả 8 trang một lượt → lọc nhiễu Header/Footer & sắp xếp Reading Order.
     - **Bước B:** Duyệt qua toàn bộ vùng của 8 trang:
       - Vùng `TEXT/HEADING/CAPTION` khớp `native_spans` (Fast-path): ghép text ngay lập tức (0ms GPU).
       - Vùng `TEXT/HEADING/CAPTION` không có text layer (Scan): thu thập toàn bộ ảnh crop vào danh sách `pending_text_crops`.
       - Vùng `FORMULA_BLOCK`: thu thập toàn bộ ảnh crop vào danh sách `pending_formula_crops`.
       - Vùng `FIGURE`: nén PNG (hoặc đẩy nén PNG sang thread pool).
     - **Bước C:** Gọi **1 lần** `formula_recognizer.recognize_batch(pending_formula_crops, batch_size=16)` và **1 lần** `text_ocr.recognize_batch(pending_text_crops, batch_size=32)` cho cả cửa sổ 8 trang, điền kết quả trở lại các `ContentBlock` tương ứng.
     - **Bước D:** Xử lý các vùng `TABLE` (nếu có) qua `TableRecognizer`, cập nhật thanh tiến trình UI mượt mà theo từng trang trong cửa sổ.

### Phase 6: Tối ưu Hậu xử lý OMML & Kiểm thử Nghiệm thu (`src/builders/math_converter.py`)
1. **Chốt chặn trước `Pandoc` (`src/builders/math_converter.py`):**
   - Thêm hàm kiểm tra nhanh cân bằng ngoặc `{}` và lọc chuỗi rác (< 0.05ms) trước khi gọi `_latex_to_omml_via_pandoc`, đồng thời thêm bộ nhớ đệm `@lru_cache(maxsize=512)` cho `latex_to_omml` (vì sách kỹ thuật lặp lại các ký hiệu/công thức giống nhau như $Z = R + jX$, $U_{rms}$ hàng chục lần xuyên suốt 181 trang!).
2. **Kiểm thử & Đo đạc Nghiệm thu (Benchmark trước/sau):**
   - Test 1 (Unit & VRAM check): Xác nhận toàn bộ model chạy trên `cuda:0` / `CUDAExecutionProvider`, tổng VRAM đỉnh **< 4.5 GB / 6.0 GB**.
   - Test 2 (Độ chính xác): Chạy kiểm thử trên `NHÓM 02-TNVL2-TIẾT 7.pdf` và trích đoạn *Lý thuyết mạch* (cả chế độ có text layer lẫn giả lập trang scan `is_native_text=False` để kiểm chứng dấu tiếng Việt của `VietOCR` và công thức `UniMERNet` sang Equation OMML trong Word).
   - Test 3 (Hiệu năng file lớn ~181–183 trang): Đo tổng thời gian thực tế, mức tải GPU (%) và CPU (%), đối chiếu trực tiếp với mục tiêu **~45–110 giây** cho file hybrid ~181 trang.

---

## 3. Dự kiến Mức sử dụng Tài nguyên sau Nâng cấp

| Thành phần | Thiết bị chạy | VRAM chiếm dụng | Ghi chú |
| :--- | :---: | :---: | :--- |
| `PyMuPDF` + OpenCV Watermark Filter | CPU Pool (4–6 threads / 24T) | `0 MB` | Queue 12 trang chỉ tốn ~300 MB / 32 GB RAM |
| `DocLayout-YOLO` (FP16, batch=8) | GPU (`cuda:0` PyTorch) | `~400 – 550 MB` | Xử lý 8 trang/lượt (~0.12–0.20s/8 trang) |
| `UniMERNet-Small` (BF16, batch=16, KV-cache) | GPU (`cuda:0` PyTorch) | `~1,300 – 1,600 MB` | Thay thế hoàn toàn `rapid_latex_ocr` |
| `PP-OCRv4_det` (CUDA) + `VietOCR` (FP16, batch=32) | GPU (`CUDA EP` + PyTorch) | `~550 – 750 MB` | Chuẩn dấu tiếng Việt cho trang Scan & Bảng |
| `RapidTable (SLANet-plus)` | GPU (`CUDA EP`) | `~350 – 450 MB` | Chỉ kích hoạt trên trang có bảng |
| **Tổng đỉnh toàn hệ thống** | **CPU (~25–40%) + GPU (~75–95%)** | **~2.8 – 3.6 GB / 6.0 GB** | **An toàn tuyệt đối trên RTX 3050 6 GB** |
