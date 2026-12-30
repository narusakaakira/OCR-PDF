# OCR-PDF — Chuyển đổi PDF Kỹ thuật sang Word (`.docx` OMML) & Markdown trên Local GPU

Ứng dụng Desktop (`PySide6`) và CLI chạy **100% Local / Offline** giúp chuyển đổi các giáo trình, sách chuyên khảo và báo cáo kỹ thuật từ **PDF** (cả PDF có sẵn lớp văn bản, PDF hỗn hợp lẫn PDF Scan) sang **Microsoft Word (`.docx`)** và **Markdown (`.md`)** với độ trung thực cao về bố cục, tiếng Việt có dấu, bảng biểu và công thức toán học chỉnh sửa được.

Hệ thống được thiết kế chuyên biệt để khai thác tối đa các dòng card đồ họa phổ thông **6 GB VRAM** (như **NVIDIA RTX 3050**) kết hợp CPU đa nhân, không phụ thuộc bất kỳ API đám mây nào.

---

## Tính năng nổi bật

- **Công thức toán học $\rightarrow$ Word Equation gốc (`w:oMath` OMML):**
  - Nhận diện công thức toán kỹ thuật phức tạp (phân số nhiều tầng, hệ phương trình vi phân, ma trận, tích phân, ký hiệu điện/vật lý) cho cả **công thức khối**, **công thức nội dòng (inline)** và **công thức trong ô bảng** bằng **`UniMERNet-Base`** (`bfloat16` + KV-cache + 3-Tier Dynamic Token Batching + Perceptual RAM Cache trên CUDA, tự động fallback offline về `UniMERNet-Small`).
  - Hậu xử lý LaTeX chuyên sâu: bóc vỏ ma trận đệm `\begin{array}` rỗng gây lệch dòng, dọn sạch các macro định dạng thừa (`\ensuremath`, `\boldmath`, `\textbf`...), khử lặp token ngắn, tách phần chú thích tiếng Việt nằm chung dòng công thức và bảo toàn văn bản dự phòng (`fallback_text`) cho ký hiệu inline.
  - Tự động biên dịch LaTeX sang **OMML (`w:oMath`)** nhúng trực tiếp vào Word để bấm vào chỉnh sửa ngay (tốc độ < 1ms qua `latex2mathml` + Microsoft `MML2OMML.XSL` kết hợp `@lru_cache`), tích hợp chốt chặn kiểm định XML chặn rò rỉ lệnh LaTeX và ô vuông rỗng cơ sở (`□`) để tự động chuyển qua `Pandoc` hoặc ảnh crop `300 DPI` sắc nét.
  - Tự động ghép cặp số thứ tự công thức (ví dụ `(1.12)`) nằm cùng hàng bằng Tab-stop chuẩn trong `.docx` và `\tag{1.12}` trong `.md`.
- **Hybrid OCR Tiếng Việt chuẩn dấu:**
  - **Fast-path (`0ms` GPU):** Tự động trích xuất trực tiếp văn bản gốc từ `PyMuPDF` kèm thuộc tính in đậm/in nghiêng nếu trang PDF có sẵn text layer sạch.
  - **Scan-path (GPU Batching):** Với trang PDF scan hoặc vùng ảnh thiếu text layer, kết hợp **`PP-OCRv4_det`** (CUDA) để tách dòng chữ và gom batch chạy qua **`VietOCR` (`vgg_seq2seq` FP16 trên CUDA)** để nhận diện chính xác tiếng Việt có dấu.
- **Tái tạo Bảng biểu Lai cấp Ô (`Cell-level Hybrid`, giữ `rowspan` / `colspan`):**
  - Sử dụng **`RapidTable` (`SLANet-plus` trên CUDA)** để tách lưới ô, sau đó phân luồng thông minh từng ô: giữ nguyên văn bản vector sạch kèm chỉ số `<sub>`/`<sup>`, đưa ô công thức toán qua `UniMERNet`, và đưa ô ảnh scan qua `VietOCR`.
- **Lọc nhiễu tự động & Giữ nguyên Hình vẽ / Đồ thị sắc nét:**
  - Khử dấu chìm (watermark) nền mờ tốc độ cao bằng toán tử C++ SIMD của OpenCV chạy đa luồng trên CPU.
  - Tự động loại bỏ Header, Footer, Số trang lặp lại và sắp xếp đúng thứ tự đọc (hỗ trợ cả bố cục 1 cột và 2 cột theo giải thuật `XY-cut`).
  - Cắt và chèn nguyên gốc các vùng hình vẽ, sơ đồ mạch, đồ thị ở độ phân giải cao (250–300 DPI).
- **Windowed Multi-Page GPU Batching (Tối ưu cho 6 GB VRAM):**
  - Xử lý theo cửa sổ `8 trang/lượt`, gom toàn bộ vùng bố cục, công thức toán và dòng chữ scan của nhiều trang thành các lô tensor lớn đưa vào GPU một lần, kèm cơ chế tự động chia nhỏ batch nếu gặp `CUDA OutOfMemoryError`.
- **Xuất kép `.docx` + `.md` cho AI Agent / RAG:**
  - Tùy chọn xuất thêm file Markdown sạch (`.md` kèm thư mục ảnh `<tên_file>_images/` và công thức `$...$` / `$$...$$`) để làm ngữ cảnh cho LLM.

---

## Kiến trúc hệ thống

```mermaid
flowchart TD
    UI["Desktop UI (PySide6) / CLI"] --> Orch["ConversionPipeline<br/>(Windowed Batching W = 8 trang)"]

    Orch --> CPU_Pre["CPU ThreadPool Producer<br/>PyMuPDF Render 250-300 DPI + Check Text Layer<br/>+ Khử Watermark (OpenCV C++)"]
    CPU_Pre --> Queue["In-Memory Page Queue (RAM)<br/>Zero Temp Disk I/O"]

    Queue --> GPU["GPU Batch Consumer (CUDA FP16 / BF16)"]
    subgraph GPU_Models ["Tổ hợp Model AI trên GPU (~3.2 - 4.2 GB VRAM)"]
        YOLO["1. Layout Analysis: DocLayout-YOLO (FP16 batch)"]
        YOLO --> EXT["2. Content Extractors<br/>- Native Text: PyMuPDF Fast-path + Inline Math Split<br/>- Scan Text: PP-OCRv4_det + VietOCR (FP16 batch)<br/>- Formula: UniMERNet-Base (BF16 + 3-Tier Batch + RAM Cache)<br/>- Table: RapidTable SLANet-plus (Cell-level Hybrid)<br/>- Figure: High-DPI PNG Crop"]
    end
    GPU --> YOLO

    EXT --> AST["DocumentAST (H1-H4 Outline, Equation Pairing, Reading Order)"]
    AST --> DOCX["DocxBuilder<br/>python-docx + Validated OMML Math (XSLT / Pandoc / 300-DPI Fallback)"]
    AST --> MD["MdBuilder<br/>Markdown + LaTeX + images/"]
```

### Công nghệ & Mô hình sử dụng

| Thành phần | Công nghệ / Model | Thiết bị & Độ chính xác |
| :--- | :--- | :--- |
| **PDF Render & Vector Text** | `PyMuPDF (fitz)` + `OpenCV` C++ | CPU Multi-thread (`ThreadPoolExecutor`) |
| **Phân tích bố cục (Layout)** | `DocLayout-YOLO` (`DocStructBench`, `imgsz=1024`) | GPU PyTorch (`FP16`, batched) |
| **Công thức Toán $\rightarrow$ LaTeX** | `UniMERNet-Base` (`wanderkid/unimernet_base`, fallback `unimernet_small`) | GPU PyTorch (`BF16` + KV-cache + 3-Tier Batch + RAM Cache) |
| **Phát hiện & Đọc chữ Tiếng Việt** | `PP-OCRv4_det` + `VietOCR` (`vgg_seq2seq`) | GPU ONNX Runtime (`CUDA EP`) + PyTorch (`FP16`) |
| **Nhận diện cấu trúc bảng** | `RapidTable` (`SLANet-plus`) + Cell-level Hybrid | GPU ONNX Runtime (`CUDA EP`) |
| **LaTeX $\rightarrow$ Word Math & DOCX** | `latex2mathml` + `MML2OMML.XSL` / `Pandoc` + `python-docx` | CPU (In-memory XSLT + OMML Validator + `@lru_cache`) |
| **Giao diện người dùng** | `PySide6` (Qt6) + CLI (`argparse`) | Desktop Windows |

---

## Hiệu năng thực tế

Đo kiểm trên cấu hình **Intel Core i7-13700F (16C/24T) + NVIDIA GeForce RTX 3050 (6 GB VRAM) + 32 GB RAM**:

- **Mức tiêu thụ VRAM đỉnh:** `~3.85 – 4.20 GB / 6.00 GB` (giữ sẵn toàn bộ 4 nhóm model trên GPU, có cơ chế tự động giảm batch khi chạm ngưỡng VRAM).
- **Giáo trình kỹ thuật trọn bộ 181 trang (*Tín hiệu và Hệ thống*, chứa `2.270` công thức `<m:oMath>`, `446` công thức đánh số cùng hàng, `25` bảng biểu và `79` hình vẽ):** Hoàn tất toàn trình xuất đồng thời `.docx` + `.md` trong **`~242 giây` (`~1.34 giây/trang`)** với chế độ độ chính xác cao `UniMERNet-Base` (`0` lỗi rò rỉ lệnh LaTeX bên trong `<m:oMath>` và `0` lỗi ô vuông `□` thiếu cơ sở).
- **Báo cáo thí nghiệm Vật lý 23 trang (kèm 6 bảng số liệu + 20 công thức + đồ thị):** Hoàn tất toàn trình ra cả `.docx` (OMML chỉnh sửa được) và `.md` trong `~62–74 giây` (tính cả thời gian nạp model lần đầu).

---

## Cấu trúc thư mục

```text
OCR-PDF/
├── docs/                       # Bộ tài liệu thiết kế kỹ thuật, PRD, kiến trúc & benchmark
│   ├── 00_ENVIRONMENT.md
│   ├── 01_PRD.md
│   ├── 02_ARCHITECTURE.md
│   ├── 03_DATA_AND_API_CONTRACT.md
│   ├── 04_SYSTEM_FLOW.md
│   ├── 05_PERFORMANCE_BRAINSTORM_AND_BENCHMARK.md
│   ├── 06_UPGRADE_PLAN_OPTION_B.md
│   └── 07_INCIDENT_INVESTIGATION_AND_REMEDIATION_PLAN.md
├── models/                     # Thư mục tự động tải & lưu cache trọng số AI offline (gitignored)
├── src/
│   ├── ai/                     # Các engine AI chạy trên GPU
│   │   ├── layout.py           # DocLayout-YOLO (predict_batch FP16)
│   │   ├── formula.py          # UniMERNet-Base/Small (3-Tier batch BF16 + KV-cache + RAM Cache)
│   │   ├── ocr_text.py         # PP-OCRv4_det + VietOCR (recognize_batch FP16)
│   │   └── table.py            # RapidTable SLANet-plus (Cell-level Hybrid)
│   ├── builders/               # Bộ dựng tài liệu đầu ra
│   │   ├── math_converter.py   # Chuẩn hóa LaTeX & kiểm định chuyển đổi Word OMML (<m:oMath>)
│   │   ├── docx_builder.py     # Dựng file Word (.docx) kèm ghép số công thức cùng hàng
│   │   └── md_builder.py       # Dựng file Markdown (.md) + thư mục ảnh
│   ├── core/                   # Xử lý PDF & lọc nhiễu
│   │   ├── pdf_loader.py       # Nạp/render PDF đa luồng + trích xuất vector & đánh dấu font toán
│   │   └── noise_filter.py     # Khử watermark OpenCV C++, lọc Header/Footer, XY-cut
│   ├── models/
│   │   └── ast_schema.py       # Định nghĩa cấu trúc trung gian DocumentAST
│   ├── ui/
│   │   └── main_window.py      # Giao diện Desktop PySide6
│   └── pipeline.py             # Điều phối Producer-Consumer, tách Inline Math & Windowed Batching
├── tests/
│   └── test_remediation.py     # Bộ kiểm thử hồi quy cho LaTeX cleanup, OMML guard, TOC & Heading
├── main.py                     # Điểm khởi chạy ứng dụng (GUI & CLI)
├── requirements.txt            # Danh sách thư viện Python
└── BRAINSTORM.md               # Tài liệu phác thảo ý tưởng ban đầu
```

---

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (64-bit)
- **GPU:** NVIDIA GPU hỗ trợ CUDA 12 (khuyến nghị từ **6 GB VRAM** trở lên)
- **Python:** `3.12` (khuyến nghị quản lý bằng [`uv`](https://github.com/astral-sh/uv))
- **Tùy chọn khuyến nghị trên máy:** Microsoft Office (để tận dụng sẵn file `MML2OMML.XSL` chuyển công thức siêu tốc) và/hoặc [Pandoc](https://pandoc.org/) làm bộ chuyển đổi dự phòng.

### 2. Tạo môi trường ảo và cài đặt thư viện

```powershell
# 1. Tạo môi trường ảo Python 3.12
uv venv .venv --python 3.12

# 2. Cài đặt PyTorch 2.6 hỗ trợ CUDA 12.4
uv pip install --python .\.venv\Scripts\python.exe torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 3. Cài đặt các thư viện phụ thuộc chính
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 4. Cài đặt package định nghĩa kiến trúc UniMERNet và VietOCR (dùng --no-deps để giữ nguyên bản PyTorch CUDA)
uv pip install --python .\.venv\Scripts\python.exe --no-deps unimernet==0.2.3 vietocr==0.3.13
```

> **Lưu ý:** Ở lần chạy đầu tiên, ứng dụng sẽ tự động tải các bộ trọng số (`DocLayout-YOLO`, `UniMERNet-Base` / `UniMERNet-Small`, `VietOCR vgg_seq2seq`) vào thư mục `models/`. Từ các lần chạy tiếp theo, ứng dụng hoạt động **100% Offline**.

---

## Hướng dẫn sử dụng

### 1. Chạy giao diện Desktop (GUI)
```powershell
.\.venv\Scripts\python.exe main.py
```
1. Bấm **Browse Input...** chọn file `.pdf` cần chuyển đổi.
2. Chọn thư mục lưu kết quả (mặc định lưu cùng thư mục với file PDF gốc).
3. Tick chọn *"Xuất thêm file Markdown (.md) + ảnh để dùng cho AI Agent"* nếu cần.
4. Bấm **Chuyển đổi sang Word** và theo dõi tiến trình xử lý batch GPU trực tiếp trên khung Log.

### 2. Chạy chế độ dòng lệnh (Headless CLI)
```powershell
# Chỉ xuất file Word (.docx)
.\.venv\Scripts\python.exe main.py --cli --input "duong_dan/tai_lieu.pdf" --output "thu_muc_ket_qua/"

# Xuất đồng thời cả Word (.docx) và Markdown (.md + ảnh)
.\.venv\Scripts\python.exe main.py --cli --input "duong_dan/tai_lieu.pdf" --output "thu_muc_ket_qua/" --md
```

---

## Tài liệu kỹ thuật chi tiết

Xem thêm chi tiết thiết kế và báo cáo đo kiểm hiệu năng trong thư mục [`docs/`](docs/):
- [00. Môi trường phát triển & Vận hành](docs/00_ENVIRONMENT.md)
- [01. Đặc tả yêu cầu sản phẩm (PRD)](docs/01_PRD.md)
- [02. Kiến trúc hệ thống & Quản lý tài nguyên](docs/02_ARCHITECTURE.md)
- [03. Cấu trúc AST & Hợp đồng API nội bộ](docs/03_DATA_AND_API_CONTRACT.md)
- [04. Luồng thực thi & Xử lý lỗi](docs/04_SYSTEM_FLOW.md)
- [05. Phân tích điểm nghẽn, So sánh công nghệ & Benchmark](docs/05_PERFORMANCE_BRAINSTORM_AND_BENCHMARK.md)
- [06. Kế hoạch nâng cấp Phương án B](docs/06_UPGRADE_PLAN_OPTION_B.md)
- [07. Nhật ký điều tra sự cố & Tinh chỉnh độ chính xác Toán/Bố cục](docs/07_INCIDENT_INVESTIGATION_AND_REMEDIATION_PLAN.md)

---

## Giấy phép (License)

Dự án được phân phối dưới giấy phép **[MIT License](LICENSE)** — Copyright (c) 2026 `narusakaakira`.

