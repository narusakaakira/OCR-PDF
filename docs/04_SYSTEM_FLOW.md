# 04. System Flow & Xử lý lỗi (Execution Flow)

## 1. Luồng xử lý chính (End-to-End Flow — Phương án B)

1. **Khởi tạo & Xác thực GPU (UI / CLI $\rightarrow$ Pipeline):**
   - Người dùng chọn `input.pdf` và `output_path` trên cửa sổ `PySide6` (hoặc `--cli`), bấm **Chuyển đổi**.
   - Pipeline thực hiện **Warm-up** một lần toàn bộ model lên VRAM **RTX 3050 (6 GB)**: `DocLayout-YOLO` (FP16), `UniMERNet-Small` (BF16 + KV-cache), `PP-OCRv4_det` (CUDA) + `VietOCR` (FP16), và `RapidTable` (CUDA).
   - Hệ thống kiểm tra thực tế `torch.cuda` và `session.get_providers()` để in trạng thái thiết bị thật lên Log UI (không báo giả trên GPU nếu có thành phần rơi về CPU).
2. **Tiền xử lý song song theo luồng (CPU Producer Pool trên `i7-13700F`):**
   - `ThreadPoolExecutor` (4–6 luồng) dùng `PyMuPDF` đọc và render các trang PDF ở 250–300 DPI:
     - **Khử Watermark nền tốc độ cao:** Chạy `suppress_watermark_image` bằng toán tử C++ của OpenCV ngay trên worker thread để tạo sẵn `cleaned_rgb`.
     - **Kiểm tra Fast-path:** Trích xuất `native_spans` (lọc chữ mờ chéo trang và kiểm tra lỗi mã hóa font) $\rightarrow$ gắn cờ `is_native_text`.
     - Đẩy `LoadedPage` vào hàng đợi RAM `page_queue` (`maxsize = 12` trang, ~300 MB trên 32 GB RAM).
3. **Phân tích bố cục theo Cửa sổ Trang (Windowed Batch trên GPU):**
   - Consumer lấy mỗi lượt một cửa sổ **`W = 8 trang`** từ `page_queue`.
   - `LayoutAnalyzer.predict_batch` chạy `DocLayout-YOLO` FP16 cho cả 8 trang trong 1 lần gọi GPU.
   - `noise_filter` loại bỏ các vùng Header/Footer/Số trang/nhãn nhiễu và sắp xếp theo **Reading Order** (1 cột hoặc 2 cột).
4. **Trích xuất nội dung Gom lô thực sự (True Dynamic Batching trên GPU):**
   - **Vùng `Text/Heading/Caption`:**
     - Nếu khớp `native_spans` (Fast-path): ghép trực tiếp văn bản gốc kèm định dạng đậm/nghiêng (`0ms` GPU).
     - Nếu là trang Scan (hoặc vùng không có text layer): gom toàn bộ ảnh crop văn bản của cửa sổ 8 trang vào `TextOCR.recognize_batch` (`PP-OCRv4_det` cắt dòng $\rightarrow$ gom batch 32–64 dòng qua **`VietOCR` FP16** để đọc chuẩn dấu tiếng Việt).
   - **Vùng `Formula`:** Gom toàn bộ ảnh crop công thức của cả cửa sổ 8 trang vào `FormulaRecognizer.recognize_batch(batch_size=16)` chạy qua **`UniMERNet-Small` (BF16 + KV-cache)** trên GPU $\rightarrow$ chuỗi LaTeX sạch.
   - **Vùng `Table`:** Chạy qua `TableRecognizer` (`RapidTable` CUDA + `VietOCR`) $\rightarrow$ `html_table` giữ `rowspan`/`colspan`.
   - **Vùng `Figure/Chart`:** Crop trực tiếp từ ảnh gốc `image_rgb` sắc nét $\rightarrow$ PNG bytes.
5. **Dựng tài liệu đầu ra (CPU Builders):**
   - **Nhánh `.docx` (Mặc định):**
     - Duyệt `DocumentAST`: tạo Heading, Paragraph, chuyển `LaTeX` $\rightarrow$ `w:oMath` OMML (ưu tiên in-memory `latex2mathml` + Microsoft XSLT có `@lru_cache` < 1ms; chỉ gọi fallback `Pandoc` khi chuỗi LaTeX cân bằng ngoặc hợp lệ), dựng bảng Word thật và chèn ảnh `Figure`.
   - **Nhánh `.md` (Nếu người dùng tick chọn):**
     - Xuất Markdown, bảng `|...|`, công thức `$...$` / `$$...$$`, lưu ảnh vào `<stem>_images/` và gắn link tương đối.

---

## 2. Cơ chế xử lý lỗi & Fallback (Resilience)
- **Lỗi chuyển đổi `LaTeX` $\rightarrow$ `OMML`:**
  - Chốt chặn sơ bộ: Kiểm tra nhanh cân bằng ngoặc `{}` và loại bỏ chuỗi suy biến trước khi gọi `Pandoc` để tránh tốn CPU mở subprocess vô ích.
  - Fallback 1: `latex2mathml` + `MML2OMML.XSL` (có cache LRU cho các công thức/ký hiệu lặp lại trong sách kỹ thuật).
  - Fallback 2: Gọi `Pandoc` nếu cú pháp nâng cao hợp lệ.
  - Fallback 3: Nếu vẫn lỗi cú pháp, chèn ảnh crop công thức gốc hoặc chuỗi LaTeX in nghiêng vào Word để **không bao giờ làm hỏng file `.docx`**.
- **Lỗi tràn VRAM (CUDA OOM trên RTX 3050 6 GB):**
  - Trong `UniMERNet` và `VietOCR` batching: bắt `torch.cuda.OutOfMemoryError`, tự động chia nhỏ `batch_size` (`16` $\rightarrow$ `4` $\rightarrow$ `1`), gọi `torch.cuda.empty_cache()` và chạy lại lô đó một cách trong suốt.
- **Lỗi khởi tạo GPU Provider:**
  - Nếu thiếu DLL CUDA/cuDNN khiến ONNX Runtime hoặc PyTorch không nhận RTX 3050, hệ thống fallback sang CPU để không crash app nhưng **bắt buộc ghi dòng `[CẢNH BÁO]` rõ ràng lên Log UI**.
- **Lỗi đọc bảng phức tạp:**
  - Nếu `RapidTable` không parse được HTML hợp lệ, fallback chèn ảnh crop của bảng đó vào Word kèm ghi chú trong log.
