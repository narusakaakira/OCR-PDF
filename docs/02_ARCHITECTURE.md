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
        L --> E["2. Batched Extractors (Gom toàn bộ crop của 8 trang)<br/>- Native Text: Fast-path PyMuPDF spans (0ms GPU)<br/>- Scan Text: PP-OCRv4_det (CUDA) + VietOCR (FP16, batch=32)<br/>- Formula: UniMERNet-Small (BF16 + KV-cache, batch=16)<br/>- Table: RapidTable SLANet-plus (CUDA) + VietOCR<br/>- Figure: Crop ảnh gốc DPI cao"]
    end
    GPU --> L

    E --> AST["Intermediate AST (DocumentAST trong RAM)<br/>Sắp xếp Reading Order (1 cột / 2 cột)"]

    AST -->|"Mặc định"| B_DOCX["CPU: DOCX Builder<br/>XSLT / Pandoc (LaTeX -> OMML có LRU Cache) + python-docx"]
    AST -->|"Tùy chọn"| B_MD["CPU: Markdown Builder<br/>Markdown + LaTeX ($...$ / $$...$$) + images/"]

    B_DOCX --> Out1["Output: .docx"]
    B_MD --> Out2["Output: .md + images/"]
```

---

## 2. Chiến lược quản lý tài nguyên phần cứng
- **GPU (RTX 3050 – 6 GB VRAM):**
  - Toàn bộ model thường trú trên VRAM (Warm-up 1 lần), chiếm tổng cộng **~2.8 – 3.6 GB / 6.0 GB VRAM**:
    - `DocLayout-YOLO` (PyTorch FP16, batch=8): `~0.45 GB`
    - `UniMERNet-Small` (`wanderkid/unimernet_small`, PyTorch BF16 + KV-cache, batch=16): `~1.45 GB`
    - `PP-OCRv4_det` (ONNX CUDA EP) + `VietOCR` (`vgg_seq2seq` PyTorch FP16, batch=32): `~0.65 GB`
    - `RapidTable` (`SLANet-plus` ONNX CUDA EP): `~0.40 GB`
  - **Windowed Dynamic Batching:** Gom toàn bộ vùng `Formula` và `Scan Text` trong cửa sổ 4–8 trang thành các tensor batch lớn đưa vào GPU một lần, triệt tiêu cổ chai gọi lẻ từng crop.
  - **Không Silent Fallback:** Xác minh rõ `cuda:0` và `CUDAExecutionProvider` lúc khởi tạo; nếu có model rơi về CPU phải cảnh báo trực tiếp lên UI Log.
- **RAM (32 GB):**
  - Hàng đợi `page_queue` giữ tối đa ~12 trang đã render + ảnh đã lọc watermark trong RAM (~300 MB), **không ghi ảnh tạm ra ổ cứng**.
- **CPU đa nhân (`i7-13700F` – 16 nhân / 24 luồng):**
  - Dùng `ThreadPoolExecutor` (4–6 worker nhả GIL ở tầng C++ của `PyMuPDF` và `OpenCV`) để luôn chuẩn bị sẵn các trang tiếp theo (`N+1 ... N+12`) trong lúc GPU đang giải mã batch trang hiện tại.
  - Áp dụng `@lru_cache` và kiểm tra cân bằng ngoặc `{}` trước khi chuyển đổi `LaTeX` $\rightarrow$ `OMML` để tránh gọi tiến trình `pandoc.exe` dư thừa.

---

## 3. Cấu trúc thư mục mã nguồn dự kiến (`src/`)
```text
c:\my_projects\OCR-PDF\
├── docs/                       # Tài liệu kỹ thuật (00 -> 04)
├── models/                     # Cache trọng số AI local (nếu cần)
├── src/
│   ├── __init__.py
│   ├── models/                 # Data schemas (Intermediate AST)
│   │   └── ast_schema.py
│   ├── core/                   # Xử lý PDF & tiền xử lý
│   │   ├── pdf_loader.py       # PyMuPDF render 300 DPI + check vector text
│   │   └── noise_filter.py     # Lọc Header/Footer/PageNum/Watermark
│   ├── ai/                     # Các module AI gom batch trên GPU RTX 3050
│   │   ├── layout.py           # DocLayout-YOLO (FP16, predict_batch)
│   │   ├── ocr_text.py         # PP-OCRv4_det (CUDA) + VietOCR (FP16 batch)
│   │   ├── table.py            # RapidTable SLANet-plus (CUDA)
│   │   └── formula.py          # UniMERNet-Small (BF16 + KV-cache, recognize_batch)
│   ├── builders/               # Xuất file đầu ra
│   │   ├── math_converter.py   # Pandoc / latex2mathml -> OMML
│   │   ├── docx_builder.py     # Dựng file .docx (python-docx + lxml)
│   │   └── md_builder.py       # Dựng file .md + images/
│   ├── pipeline.py             # Điều phối luồng CPU + GPU bất đồng bộ
│   └── ui/
│       └── main_window.py      # Cửa sổ Desktop PySide6
├── main.py                     # Entry point khởi chạy ứng dụng
└── BRAINSTORM.md
```
