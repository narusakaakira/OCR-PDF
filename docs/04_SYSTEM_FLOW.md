# 04. System Flow & Xử lý lỗi (Execution Flow)

## 1. Luồng xử lý chính (End-to-End Flow — Phương án B)

1. **Khởi tạo & Xác thực GPU (UI / CLI $\rightarrow$ Pipeline):**
   - Người dùng chọn `input.pdf` và `output_path` trên cửa sổ `PySide6` (hoặc `--cli`), bấm **Chuyển đổi**.
   - Pipeline thực hiện **Warm-up** một lần toàn bộ model lên VRAM **RTX 3050 (6 GB)**: `DocLayout-YOLO` (FP16), `UniMERNet-Base` (fallback offline `UniMERNet-Small`, BF16 + KV-cache), `PP-OCRv4_det` (CUDA) + `VietOCR` (FP16), và `RapidTable` (CUDA).
   - Hệ thống kiểm tra thực tế `torch.cuda` và `session.get_providers()` để in trạng thái thiết bị thật lên Log UI (không báo giả trên GPU nếu có thành phần rơi về CPU).
2. **Tiền xử lý song song theo luồng (CPU Producer Pool trên `i7-13700F`):**
   - `ThreadPoolExecutor` (4–6 luồng) dùng `PyMuPDF` đọc và render các trang PDF ở 250–300 DPI:
     - **Khử Watermark nền tốc độ cao:** Chạy `suppress_watermark_image` bằng toán tử C++ của OpenCV ngay trên worker thread để tạo sẵn `cleaned_rgb`.
     - **Kiểm tra Fast-path & Đánh dấu Font Toán:** Trích xuất `native_spans` (lọc chữ mờ chéo trang, đổi ký tự `Wingdings` sang bullet Unicode, gắn cờ `needs_math_ocr = True` cho các font toán như `CambriaMath`, `Symbol`, `MT-Extra` và kẹp lại hộp dọc `bbox` quanh `origin_y`) $\rightarrow$ gắn cờ `is_native_text`.
     - Đẩy `LoadedPage` vào hàng đợi RAM `page_queue` (`maxsize = 12` trang, ~300 MB trên 32 GB RAM).
3. **Phân tích bố cục theo Cửa sổ Trang (Windowed Batch trên GPU):**
   - Consumer lấy mỗi lượt một cửa sổ **`W = 8 trang`** từ `page_queue`.
   - `LayoutAnalyzer.predict_batch` chạy `DocLayout-YOLO` FP16 cho cả 8 trang trong 1 lần gọi GPU.
   - `noise_filter` loại bỏ các vùng Header/Footer/Số trang/nhãn nhiễu và sắp xếp theo **Reading Order** (1 cột hoặc 2 cột).
4. **Trích xuất nội dung Gom lô thực sự (Unified GPU Batching trên cửa sổ 8 trang):**
   - **Vùng `Text/Heading/Caption`:**
     - Nếu khớp `native_spans` (Fast-path): gom dòng theo `origin_y`, giữ ngắt dòng cho Mục lục / Danh sách, phân cấp chính xác `H1`..`H4`. Với biến chữ cái Latin đơn lẻ thuộc font `CambriaMath` (`k`, `m`, `s`...), chuyển thẳng sang `InlineSpan` toán học (`0ms` GPU); với các cụm ký hiệu toán nội dòng phức tạp hơn, gom hộp bao (kẹp biên không liếm vào dấu câu kế cận), lưu `fallback_text` dự phòng và đưa ảnh cắt vào lô công thức.
     - Nếu là trang Scan (hoặc vùng không có text layer): gom toàn bộ ảnh crop văn bản của cửa sổ 8 trang vào `TextOCR.recognize_batch` (`PP-OCRv4_det` cắt dòng $\rightarrow$ gom batch 48 dòng qua **`VietOCR` FP16** để đọc chuẩn dấu tiếng Việt).
   - **Vùng `Formula` (Khối + Inline + Ô bảng):**
     - Kiểm tra chống nhận nhầm đoạn văn tiếng Việt thành công thức (`_is_false_positive_formula_region`) và tự động tách các cụm chú thích tiếng Việt nằm bên phải dòng công thức (như `với m = số nguyên dương`) ra thành văn bản chuẩn (`_split_trailing_vietnamese_from_formula`).
     - Gom chung toàn bộ ảnh công thức khối, công thức inline và ô công thức trong bảng của cả cửa sổ 8 trang vào `FormulaRecognizer.recognize_batch` chạy qua **`UniMERNet-Base` (BF16 + KV-cache + 3-Tier Dynamic Token `88/288/1024` + Perceptual RAM Cache)** $\rightarrow$ bóc vỏ `\begin{array}` rỗng, dọn macro rác, khử lặp ngắn $\rightarrow$ chuỗi LaTeX sạch.
   - **Vùng `Table` (Cell-level Hybrid):** `RapidTable` (`SLANet-plus` CUDA) tách lưới ô giữ `rowspan`/`colspan`; từng ô được phân luồng lấy từ `native_spans` (giữ `<sub>`/`<sup>`), `UniMERNet` (gắn `<span data-latex="...">`), hoặc `VietOCR` (cho trang scan).
   - **Vùng `Figure/Chart`:** Crop trực tiếp từ ảnh gốc `image_rgb` sắc nét $\rightarrow$ PNG bytes.
   - **Ghép số thứ tự công thức:** Các nhãn rời dạng `(1.12)` nằm cùng hàng bên phải `FORMULA_BLOCK` được ghép trực tiếp vào thuộc tính `ContentBlock.equation_number`.
5. **Dựng tài liệu đầu ra (CPU Builders):**
   - **Nhánh `.docx` (Mặc định):**
     - Duyệt `DocumentAST`: tạo Heading `H1..H4`, Paragraph, chuyển `LaTeX` $\rightarrow$ `w:oMath` OMML qua chuỗi kiểm định nghiêm ngặt (ưu tiên in-memory `latex2mathml` + Microsoft XSLT có `@lru_cache` < 1ms nếu MathML không rò rỉ lệnh `\` và OMML không bị rỗng cơ sở `<m:e>`; gọi fallback `Pandoc` khi cần). Các công thức có `equation_number` được dàn cùng hàng bằng 2 Tab-stop (giữa trang + sát lề phải).
   - **Nhánh `.md` (Nếu người dùng tick chọn):**
     - Xuất Markdown, bảng `|...|` (tự đổi `|` trong toán thành `\vert`), công thức `$...$` / `$$... \tag{...}$$`, lưu ảnh vào `<stem>_images/` và gắn link tương đối.

---

## 2. Cơ chế xử lý lỗi & Fallback (Resilience)
- **Lỗi chuyển đổi `LaTeX` $\rightarrow$ `OMML` & Bảo toàn hiển thị:**
  - Chốt chặn sơ bộ: Chuẩn hóa các macro LaTeX (`\ensuremath`, `\boldmath`, `\textbf`, `\operatorname*`, `\Big`...) và kiểm tra nhanh cân bằng ngoặc `{}` trước khi biên dịch.
  - Tầng 1 (XSLT tốc độ cao + Kiểm định XML): `latex2mathml` + `MML2OMML.XSL` (có cache LRU). Nếu phát hiện chuỗi MathML còn sót lệnh LaTeX thô (`\...`) hoặc cây OMML có phần tử cơ sở `<m:e>` rỗng trước chỉ số trên/dưới (`_has_invalid_omml` — nguyên nhân gây ô vuông nét đứt `□` trong Word), kết quả XSLT bị từ chối ngay để chuyển tầng.
  - Tầng 2 (`Pandoc`): Gọi `Pandoc` chuyển sang OMML và kiểm định lại qua `_has_invalid_omml`.
  - Tầng 3 (Fallback an toàn tuyệt đối): Với `FORMULA_BLOCK`, ưu tiên chèn ảnh crop PNG `300 DPI` gốc sắc nét; với `InlineSpan`, khôi phục `fallback_text` từ lớp văn bản gốc của PDF (nếu sạch) hoặc chuỗi LaTeX sạch để **không bao giờ làm mất chữ hay làm hỏng file `.docx`**.
- **Lỗi tràn VRAM (CUDA OOM trên RTX 3050 6 GB):**
  - Trong `UniMERNet` và `VietOCR` batching: bắt `torch.cuda.OutOfMemoryError`, tự động chia nhỏ `batch_size` (`16` $\rightarrow$ `4` $\rightarrow$ `1`), gọi `torch.cuda.empty_cache()` và chạy lại lô đó một cách trong suốt.
- **Lỗi khởi tạo GPU Provider:**
  - Nếu thiếu DLL CUDA/cuDNN khiến ONNX Runtime hoặc PyTorch không nhận RTX 3050, hệ thống fallback sang CPU để không crash app nhưng **bắt buộc ghi dòng `[CẢNH BÁO]` rõ ràng lên Log UI**.
- **Lỗi đọc bảng phức tạp:**
  - Nếu `RapidTable` không parse được HTML hợp lệ, fallback chèn ảnh crop của bảng đó vào Word kèm ghi chú trong log.
