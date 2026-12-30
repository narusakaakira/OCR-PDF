# 02. System Architecture & Sơ đồ khối

## 1. Kiến trúc tổng thể (Phương án B — Windowed Multi-Page GPU Batching)
Hệ thống thiết kế theo mô hình **Modular Pipeline kết hợp Multi-Thread CPU Producer & Windowed GPU Batch Consumer**, khai thác cân bằng **i7-13700F (24 luồng)**, **32 GB RAM** và **RTX 3050 (6 GB VRAM)**.

```mermaid
flowchart TD
    UI["Desktop UI (PySide6) / CLI<br/>Chọn Input PDF, Output Path, Tùy chọn .md"] --> Orch["Pipeline Orchestrator<br/>(Windowed Batching W = 8 trang)"]

    Orch --> CPU_Pre["CPU ThreadPool (i7-13700F, 4-6 workers)<br/>PyMuPDF Render 250-300 DPI + Check Text Layer<br/>+ Lọc Watermark nền (OpenCV C++)"]
    CPU_Pre --> RAM["In-Memory Page Queue (32 GB RAM)<br/>Giữ ~12 trang (image_rgb + cleaned_rgb, ~300 MB)"]

    RAM --> GPU["GPU Batch Worker (RTX 3050 6 GB - FP16/BF16)"]
    subgraph GPU_Pipe ["AI Pipeline Gom Batch trên GPU"]
        L["1. Batch Layout Analysis (DocLayout-YOLO FP16)<br/>Predict 8 trang/lượt + Lọc Header/Footer/PageNum"]
        L --> E["2. Batched Extractors (Gom toàn bộ crop của 8 trang)<br/>- Native Text: Fast-path PyMuPDF spans + Inline Math Split<br/>- Scan Text: PP-OCRv4_det (CUDA) + VietOCR (FP16, batch=48)<br/>- Formula: UniMERNet-Base (BF16 + 3-Tier Token Batch + RAM Cache)<br/>- Table: RapidTable SLANet-plus (CUDA) Cell-level Hybrid<br/>- Figure: Crop ảnh gốc DPI cao"]
    end
    GPU --> L

    E --> AST["Intermediate AST (DocumentAST trong RAM)<br/>Phân cấp H1-H4, Ghép số (1.12), Reading Order 1-2 cột"]

    AST -->|"Mặc định"| B_DOCX["CPU: DOCX Builder<br/>Validated XSLT / Pandoc (LaTeX -> OMML có LRU Cache) + python-docx"]
    AST -->|"Tùy chọn"| B_MD["CPU: Markdown Builder<br/>Markdown + LaTeX ($...$ / $$...$$) + images/"]

    B_DOCX --> Out1["Output: .docx"]
    B_MD --> Out2["Output: .md + images/"]
```

---

## 2. Chiến lược quản lý tài nguyên phần cứng
- **GPU (RTX 3050 – 6 GB VRAM):**
  - Toàn bộ model thường trú trên VRAM (Warm-up 1 lần), chiếm tổng cộng **~3.2 – 4.2 GB / 6.0 GB VRAM**:
    - `DocLayout-YOLO` (PyTorch FP16, batch=8): `~0.45 GB`
    - `UniMERNet-Base` (`wanderkid/unimernet_base`, fallback `unimernet_small`, PyTorch BF16 + KV-cache + 3-Tier Dynamic Token Batching `88/288/1024`): `~1.75 GB`
    - `PP-OCRv4_det` (ONNX CUDA EP) + `VietOCR` (`vgg_seq2seq` PyTorch FP16, batch=48): `~0.65 GB`
    - `RapidTable` (`SLANet-plus` ONNX CUDA EP): `~0.40 GB`
  - **Windowed Unified Batching & Perceptual RAM Cache:** Gom chung toàn bộ ảnh công thức khối, công thức nội dòng (inline) và ô công thức trong bảng của cửa sổ 8 trang vào 1 lượt gọi batch GPU, kết hợp bộ nhớ đệm băm hình ảnh `blake2b` giúp các ký hiệu lặp lại ($x(t)$, $\omega_0$, $\delta[n]$) chỉ cần giải mã GPU đúng 1 lần.
  - **Không Silent Fallback:** Xác minh rõ `cuda:0` và `CUDAExecutionProvider` lúc khởi tạo; nếu có model rơi về CPU phải cảnh báo trực tiếp lên UI Log.
- **RAM (32 GB):**
  - Hàng đợi `page_queue` giữ tối đa ~12 trang đã render + ảnh đã lọc watermark trong RAM (~300 MB), **không ghi ảnh tạm ra ổ cứng**.
- **CPU đa nhân (`i7-13700F` – 16 nhân / 24 luồng):**
  - Dùng `ThreadPoolExecutor` (4–6 worker nhả GIL ở tầng C++ của `PyMuPDF` và `OpenCV`) để luôn chuẩn bị sẵn các trang tiếp theo (`N+1 ... N+12`) trong lúc GPU đang giải mã batch trang hiện tại.
  - Áp dụng `@lru_cache`, chuẩn hóa macro LaTeX, kiểm tra cân bằng ngoặc `{}` và hậu kiểm cấu trúc XML (`_has_invalid_omml` chặn rò rỉ lệnh LaTeX trong MathML và chặn `<m:e>` rỗng gây ô vuông `□`) trước khi nhúng OMML hoặc chuyển sang fallback `Pandoc` / ảnh PNG `300 DPI`.

---

## 3. Cấu trúc thư mục mã nguồn (`src/` & `tests/`)
```text
c:\my_projects\OCR-PDF\
├── docs/                       # Tài liệu kỹ thuật (00 -> 07)
├── models/                     # Cache trọng số AI local (unimernet_base, unimernet_small, vietocr, yolo)
├── src/
│   ├── __init__.py
│   ├── models/                 # Data schemas (Intermediate AST)
│   │   └── ast_schema.py
│   ├── core/                   # Xử lý PDF & tiền xử lý
│   │   ├── pdf_loader.py       # PyMuPDF render 250-300 DPI + đánh dấu font toán (needs_math_ocr)
│   │   └── noise_filter.py     # Lọc Header/Footer/PageNum/Watermark
│   ├── ai/                     # Các module AI gom batch trên GPU RTX 3050
│   │   ├── layout.py           # DocLayout-YOLO (FP16, predict_batch)
│   │   ├── ocr_text.py         # PP-OCRv4_det (CUDA) + VietOCR (FP16 batch)
│   │   ├── table.py            # RapidTable SLANet-plus (CUDA, Cell-level Hybrid)
│   │   └── formula.py          # UniMERNet-Base/Small (BF16 + 3-Tier batch + RAM Cache)
│   ├── builders/               # Xuất file đầu ra
│   │   ├── math_converter.py   # Chuẩn hóa LaTeX & kiểm định XSLT / Pandoc -> OMML
│   │   ├── docx_builder.py     # Dựng file .docx (python-docx + lxml + ghép số công thức)
│   │   └── md_builder.py       # Dựng file .md + images/
│   ├── pipeline.py             # Điều phối CPU/GPU, tách Inline Math & Tiếng Việt trong công thức
│   └── ui/
│       └── main_window.py      # Cửa sổ Desktop PySide6
├── tests/
│   └── test_remediation.py     # Kiểm thử hồi quy LaTeX cleanup, OMML validator, Heading & TOC
├── main.py                     # Entry point khởi chạy ứng dụng
└── BRAINSTORM.md
```
