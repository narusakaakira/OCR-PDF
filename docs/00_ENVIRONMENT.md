# Tài liệu Kỹ thuật: Môi trường phát triển & Vận hành (`.venv`)

## 1. Thông tin phần cứng & Hệ thống
- **CPU:** 13th Gen Intel Core i7-13700F (16 nhân / 24 luồng)
- **GPU:** NVIDIA GeForce RTX 3050 (6 GB VRAM, kiến trúc Ampere, Tensor Cores FP16/BF16)
- **RAM:** 32 GB
- **Python cho dự án:** `3.12.14` (trong `.venv`, tách biệt với Python 3.14 hệ thống)
- **Công cụ hệ thống:** `uv 0.12.13`, `Pandoc 3.14`, Microsoft Office XSLT (`MML2OMML.XSL`)

---

## 2. Cách kích hoạt & chạy môi trường ảo (`.venv`)

### A. Trên PowerShell (Khuyên dùng)
```powershell
# Di chuyển vào thư mục dự án
cd c:\my_projects\OCR-PDF

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# Kiểm tra đúng Python 3.12.14 trong .venv chưa
python --version
```
> *Lưu ý:* Nếu PowerShell báo lỗi chặn chạy script (`ExecutionPolicy`), chạy lệnh sau một lần:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### B. Trên Command Prompt (CMD)
```cmd
cd /d c:\my_projects\OCR-PDF
.venv\Scripts\activate.bat
python --version
```

### C. Chạy trực tiếp không cần kích hoạt (Dùng cho script / IDE / Agent)
```powershell
.\.venv\Scripts\python.exe <ten_file.py>
```

---

## 3. Kiểm tra nhanh GPU & Thư viện cốt lõi
Chạy lệnh sau để xác nhận PyTorch và ONNX Runtime đều nhận đúng RTX 3050:
```powershell
.\.venv\Scripts\python.exe -c "import torch, onnxruntime as ort; print('Torch CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('ORT:', ort.get_available_providers())"
```
**Kết quả chuẩn:**
- `Torch CUDA: True NVIDIA GeForce RTX 3050`
- `ORT: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`

---

## 4. Danh sách thư viện chuẩn cho Kiến trúc Nâng cấp (Phương án B)
| Nhóm | Thư viện & Phiên bản | Vai trò |
| :--- | :--- | :--- |
| **Deep Learning / GPU** | `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `onnxruntime-gpu==1.23.2` | Chạy inference AI trên RTX 3050 (PyTorch FP16/BF16 + ONNX CUDA EP). *Lưu ý: Gỡ bỏ gói `onnxruntime` CPU trùng lặp để tránh ghi đè DLL CUDA.* |
| **PDF & Ảnh** | `pymupdf==2.2`, `opencv-python-headless`, `pillow==13.0.0` | Render PDF đa luồng (250–300 DPI), check text layer, khử watermark C++ vector hóa |
| **Layout & Bảng** | `doclayout-yolo==0.0.4`, `rapid-table==3.0.2` (`SLANet-plus`) | Layout Analysis theo batch FP16 trên GPU, nhận diện cấu trúc bảng `rowspan`/`colspan` |
| **Text OCR (Tiếng Việt + Anh)** | `rapidocr-onnxruntime==1.4.4` (`PP-OCRv4_det`) + **`vietocr`** (`vgg_seq2seq` FP16) | Hybrid OCR trên GPU: `PP-OCRv4_det` bắt tọa độ dòng chữ + `VietOCR` gom batch nhận diện chuẩn dấu tiếng Việt |
| **Formula $\rightarrow$ LaTeX** | `unimernet==0.2.3`, `transformers`, `accelerate`, `safetensors` (**`UniMERNet-Base`**: `wanderkid/unimernet_base`, fallback offline `wanderkid/unimernet_small`) | Nhận diện công thức toán kỹ thuật trên GPU (`bfloat16` + KV-cache + 3-Tier Dynamic Token Batching + Perceptual RAM Cache) |
| **Toán & Word** | `latex2mathml==3.81.1`, `python-docx==1.2.0`, `lxml==6.2.1` (+ `Pandoc 3.14`) | Chuẩn hóa LaTeX, kiểm định & chuyển LaTeX $\rightarrow$ OMML (kèm `@lru_cache`, chặn ô vuông `□` rỗng cơ sở) và dựng file `.docx` |
| **Giao diện Desktop** | `PySide6==6.12.1` | Cửa sổ chọn file PDF input / thư mục output, log trạng thái thiết bị GPU/CPU |

---

## 5. Quản lý gói với `uv`
```powershell
# Cài thêm thư viện mới vào .venv
uv pip install --python .venv\Scripts\python.exe <ten_goi>

# Xuất danh sách thư viện hiện tại
uv pip freeze --python .venv\Scripts\python.exe > requirements.txt
```
