# Brainstorm: Ứng dụng OCR chuyển đổi PDF sang Word (Local GPU)

> **Trạng thái:** Giai đoạn Brainstorming (chưa code)  
> **Phần cứng mục tiêu:** NVIDIA GeForce RTX 3050 (6 GB VRAM)

## 1. Mục tiêu & Yêu cầu cốt lõi
Xây dựng ứng dụng chạy hoàn toàn local trên GPU để chuyển đổi nhanh PDF sang Word (`.docx`) với độ trung thực cao:
- **Bảng (PDF)** $\rightarrow$ **Bảng gốc trong Word** (giữ cấu trúc dòng/cột, merge cells).
- **Công thức toán (PDF)** $\rightarrow$ **MathText / Equation gốc trong Word** (OMML - có thể chỉnh sửa được).
- **Ảnh, đồ thị (PDF)** $\rightarrow$ **Ảnh trong Word** (giữ đúng vị trí, độ phân giải tốt).
- **Cấu trúc & Nội dung:** Giữ nguyên bố cục, thứ tự đọc (reading order), tiêu đề, đoạn văn, danh sách.

---

## 2. Các bài toán xử lý phải đối mặt

### Bài toán 1: Phân loại PDF (Native/Vector vs. Scan/Image vs. Hybrid)
- **Thách thức:** PDF có thể là file xuất từ Word/LaTeX (chứa text vector), file scan hoàn toàn (chỉ có ảnh), hoặc file trộn lẫn (text vector + ảnh chứa công thức/bảng). Nếu OCR toàn bộ thì chậm và dễ sai chính tả; nếu chỉ extract text thì mất công thức, bảng, hoặc lỗi font tiếng Việt.
- **Hướng giải quyết:** Kiểm tra từng trang bằng `PyMuPDF (fitz)` để phát hiện text layer. Ưu tiên dùng **Layout Analysis** trên ảnh render của trang để định vị chính xác vùng, kết hợp lấy text trực tiếp (nếu sạch) hoặc chạy OCR cho vùng scan/phức tạp.

### Bài toán 2: Phân tích bố cục & Thứ tự đọc (Layout Analysis & Reading Order)
- **Thách thức:** Tài liệu học thuật/báo cáo (như tài liệu Vật lý, kỹ thuật) thường có nhiều cột, header/footer, chú thích ảnh, công thức nằm giữa dòng (inline) hoặc đứng riêng (display). Nếu sai thứ tự đọc, file Word sẽ bị xáo trộn nội dung.
- **Hướng giải quyết:** Sử dụng model nhận diện bố cục chuyên dụng để phân loại bounding box (`Text`, `Title`, `Table`, `Formula`, `Figure`, `Caption`, `Header/Footer`) và thuật toán sắp xếp thứ tự đọc (XY-Cut hoặc LayoutReader).

### Bài toán 3: Nhận diện & Tái tạo bảng phức tạp (Table Recognition)
- **Thách thức:** Bảng có ô gộp (merged cells: `rowspan`, `colspan`), bảng không có đường viền (borderless), bảng chứa công thức toán hoặc nhiều dòng bên trong một ô.
- **Hướng giải quyết:** Tách làm 2 bước:
  1. Nhận diện cấu trúc bảng (dòng, cột, ô gộp) $\rightarrow$ xuất ra HTML/XML.
  2. OCR/Extract nội dung từng ô $\rightarrow$ map vào bảng Word (`python-docx`).

### Bài toán 4: Công thức toán học $\rightarrow$ MathText (OMML) trong Word
- **Thách thức:**
  - Phân biệt công thức đứng riêng (block/display) và công thức nằm trong dòng văn bản (inline).
  - Model OCR trả về định dạng **LaTeX**, nhưng Word không hiểu trực tiếp LaTeX mà dùng **OMML (Office Math Markup Language)**.
  - Chuyển đổi LaTeX sang OMML dễ gặp lỗi cú pháp với các ký hiệu đặc biệt, ma trận, hệ phương trình.
- **Hướng giải quyết:**
  - Dùng model nhận diện công thức sang LaTeX.
  - Chuỗi chuyển đổi chuẩn: `LaTeX` $\rightarrow$ `MathML` (qua `latex2mathml` hoặc `pandoc`) $\rightarrow$ `OMML` (qua XSLT `MML2OMML.xsl` của Microsoft hoặc `pandoc` tích hợp sẵn) $\rightarrow$ nhúng trực tiếp vào XML của `python-docx`.

### Bài toán 5: Ảnh, đồ thị & Giữ độ nét
- **Thách thức:** Cần tách riêng vùng ảnh/đồ thị (tránh nhận nhầm chữ trong đồ thị thành văn bản rời rạc bên ngoài) và giữ độ phân giải sắc nét khi đưa vào Word.
- **Hướng giải quyết:** Render trang PDF ở DPI cao (ví dụ 250–300 DPI) bằng `PyMuPDF`, crop chính xác theo bounding box `Figure/Chart` từ bước Layout Analysis và chèn ảnh vào Word kèm caption tương ứng.

### Bài toán 6: Độ chính xác tiếng Việt & Ký tự đặc biệt
- **Thách thức:** Tiếng Việt có dấu thanh điệu phức tạp, dễ nhận nhầm khi ảnh mờ hoặc font chữ lạ; văn bản kỹ thuật thường xen kẽ tiếng Việt, tiếng Anh và ký hiệu Hy Lạp ($\alpha, \beta, \Delta, \Omega...$).
- **Hướng giải quyết:** Chọn model OCR hỗ trợ tốt tiếng Việt có dấu (như PaddleOCR / VietOCR / Surya) và xử lý hậu kỳ (post-processing) chuẩn hóa Unicode (NFC).

### Bài toán 7: Tối ưu hiệu năng trên GPU 6 GB VRAM (RTX 3050)
- **Thách thức:** 6 GB VRAM là mức vừa phải. Không thể load đồng thời nhiều model lớn (hoặc các VLM 7B+ FP16) cùng lúc vì sẽ bị tràn VRAM (OOM - Out of Memory) và chậm.
- **Hướng giải quyết:**
  - **Không dùng VLM khổng lồ**, ưu tiên **Pipeline module hóa nhẹ** (tổng VRAM tiêu thụ khoảng 2–4 GB) hoặc dùng **ONNX Runtime / TensorRT / FP16**.
  - Xử lý theo batch nhỏ, giải phóng cache GPU (`torch.cuda.empty_cache()`) hợp lý giữa các giai đoạn nếu cần.

---

## 3. Công nghệ đề xuất (Tech Stack)

| Thành phần | Công nghệ / Model đề xuất | Lý do lựa chọn (phù hợp RTX 3050 6GB) |
| :--- | :--- | :--- |
| **Xử lý PDF & Render** | `PyMuPDF (fitz)` | Cực nhanh, nhẹ, render ảnh DPI cao và extract text/ảnh gốc tốt. |
| **Layout Analysis** | `DocLayout-YOLO` (hoặc `PP-Structure`) | Nhẹ (~vài trăm MB VRAM), tốc độ rất nhanh, nhận diện tốt Text, Table, Formula, Figure. |
| **Text OCR (Việt + Anh)** | `PaddleOCR (PP-OCRv4)` hoặc `VietOCR` / `Surya` | Hỗ trợ tiếng Việt tốt, chạy mượt trên GPU 6GB (hoặc ONNX). |
| **Table Recognition** | `RapidTable` / `Table-Transformer (TATR)` / `PP-Structure Table` | Tái tạo cấu trúc bảng có `rowspan`/`colspan` sang HTML chính xác, nhẹ VRAM. |
| **Formula $\rightarrow$ LaTeX** | `UniMERNet` hoặc `Texify` / `Pix2Tex` | Chuyên biệt cho công thức toán học phức tạp, nhẹ hơn nhiều so với VLM đa năng. |
| **LaTeX $\rightarrow$ Word Math (OMML)** | `pandoc` hoặc `latex2mathml` + `MML2OMML.xsl` | Tạo ra Equation gốc (`w:oMath`) chỉnh sửa được trong Microsoft Word. |
| **Tạo file Word (`.docx`)** | `python-docx` + `lxml` | Kiểm soát chi tiết đoạn văn, bảng, ảnh, font chữ, margin và nhúng OMML XML. |
| **Pipeline tham khảo** | `MinerU (Magic-PDF)` | Có thể tham khảo hoặc tận dụng kiến trúc của MinerU vì nó giải quyết đúng bài toán PDF $\rightarrow$ Markdown/LaTeX/Table trên GPU vừa phải. |

---

## 4. Định hướng bước tiếp theo (Khi bắt đầu triển khai)
1. **Khảo sát file mẫu:** Kiểm tra cấu trúc file `NHÓM 02-TNVL2-TIẾT 7.pdf` (là PDF vector hay scan, có bao nhiêu bảng, công thức, đồ thị).
2. **Chốt kiến trúc Pipeline:** Thiết kế luồng dữ liệu chuẩn (`PDF` $\rightarrow$ `Page Image` $\rightarrow$ `Layout` $\rightarrow$ `Parallel/Sequential Extractors` $\rightarrow$ `Intermediate JSON/AST` $\rightarrow$ `DOCX Builder`).
3. **Benchmark thử nghiệm:** Đo tốc độ xử lý (giây/trang) và mức tiêu thụ VRAM thực tế trên RTX 3050 cho từng module.

---

## 5. Sơ đồ khối hệ thống (System Block Diagram)

```mermaid
flowchart TD
    A["Input: File PDF"] --> B["PDF Pre-processor<br/>(PyMuPDF / fitz)"]
    B -->|"Render ảnh 250-300 DPI<br/>+ Kiểm tra Text Layer"| C["Layout Analysis<br/>(DocLayout-YOLO)"]

    C -->|"Vùng Text / Title"| D1["Text Extractor / OCR<br/>(PyMuPDF hoặc PaddleOCR)"]
    C -->|"Vùng Table"| D2["Table Recognition<br/>(RapidTable / TATR)"]
    C -->|"Vùng Formula"| D3["Formula OCR<br/>(UniMERNet / Texify)"]
    C -->|"Vùng Figure / Chart"| D4["Image Cropper<br/>(Crop ảnh gốc DPI cao)"]

    D1 --> E["Reading Order &<br/>Intermediate AST (JSON)"]
    D2 -->|"HTML Table"| E
    D3 -->|"LaTeX -> MathML -> OMML<br/>(pandoc / latex2mathml)"| E
    D4 -->|"PNG / JPEG"| E

    E --> F["DOCX Builder<br/>(python-docx + lxml)"]
    F --> G["Output: File Word (.docx)"]
```

---

## 6. Ước lượng hiệu năng tính toán (Trên RTX 3050 6 GB)

Giả sử xử lý tài liệu học thuật trung bình (mỗi trang có văn bản, 1–2 bảng hoặc 3–5 công thức, 1 hình ảnh) ở độ phân giải **250–300 DPI** với **FP16 / ONNX Runtime**:

| Giai đoạn | Công nghệ | VRAM ước tính | Thời gian / trang (ước lượng) |
| :--- | :--- | :---: | :---: |
| **1. Render PDF & Check Text** | `PyMuPDF (fitz)` (CPU) | ~0 MB | ~0.05 – 0.1s |
| **2. Layout Analysis** | `DocLayout-YOLO` | ~300 – 500 MB | ~0.05 – 0.15s |
| **3. Text OCR** | `PaddleOCR (PP-OCRv4)` | ~500 – 800 MB | ~0.3 – 0.8s *(0s nếu lấy text vector)* |
| **4. Table Recognition** | `RapidTable` / `TATR` | ~400 – 700 MB | ~0.3 – 0.8s *(nếu trang có bảng)* |
| **5. Formula $\rightarrow$ LaTeX** | `UniMERNet` / `Texify` | ~1.0 – 1.5 GB | ~0.5 – 1.5s *(tùy số công thức)* |
| **6. LaTeX $\rightarrow$ OMML & Build DOCX** | `pandoc` + `python-docx` (CPU) | ~0 MB | ~0.1 – 0.2s |
| **Tổng cộng (1 trang hỗn hợp)** | **Toàn bộ Pipeline** | **~2.5 – 4.0 GB** | **~1.5 – 3.5 giây / trang** |

> **Nhận xét:** Một tài liệu 20 trang sẽ mất khoảng **30 – 70 giây** để chuyển đổi hoàn chỉnh trên RTX 3050 6 GB, nằm gọn trong giới hạn VRAM mà không cần swap RAM.

---

## 7. Giải pháp kỹ thuật: Có cần gắn thêm GPU GTX 1060 6 GB không?

**Kết luận ngắn gọn: KHÔNG NÊN / KHÔNG CẦN THIẾT** (dù nguồn máy tính còn dư).

### Lý do kỹ thuật:
1. **Không cộng dồn VRAM thành 12 GB:** Hai GPU rời không thể tự gộp VRAM cho một model đơn lẻ (không hỗ trợ NVLink/SLI cho compute kiểu này).
2. **Chênh lệch thế hệ quá lớn (Bottleneck):**
   - **RTX 3050** (kiến trúc Ampere, Compute Capability 8.6) có **Tensor Cores**, hỗ trợ tăng tốc phần cứng **FP16/BF16**.
   - **GTX 1060** (kiến trúc Pascal, Compute Capability 6.1) **không có Tensor Cores**, chạy FP16 rất chậm (chủ yếu chạy FP32), tốc độ inference thực tế chậm hơn RTX 3050 khoảng **2.5 – 3.5 lần**.
3. **Pipeline đã vừa khít RTX 3050 6 GB:** Tổng VRAM của các model đề xuất chỉ khoảng **2.5 – 4.0 GB**, RTX 3050 dư sức gánh toàn bộ mà không cần chia tải.
4. **Chi phí vận hành & độ phức tạp cao:** Gắn thêm card cũ làm tăng nhiệt độ thùng máy, tốn thêm ~120W điện, có thể chia băng thông khe PCIe trên mainboard, và khiến code phải quản lý đa GPU (`cuda:0` vs `cuda:1`) phức tạp hơn.

### Trường hợp ngoại lệ duy nhất có thể tận dụng GTX 1060:
- Nếu sau này bạn muốn **chạy 2 tiến trình (worker) song song** để xử lý hàng loạt (batch) hàng trăm file PDF cùng lúc: `Worker 1` chạy trên RTX 3050, `Worker 2` (chậm hơn) chạy trên GTX 1060. Tuy nhiên, ở giai đoạn xây dựng và tối ưu app hiện tại, **chỉ dùng 1 card RTX 3050 là tối ưu nhất**.

---

## 8. Chiến lược tối ưu hiệu năng tối đa (Tận dụng hết phần cứng)

Để ép hiệu năng lên mức tối đa trên máy tính hiện tại, cần kết hợp tối ưu ở cả 3 tầng: **GPU**, **CPU/RAM** và **Kiến trúc Pipeline**.

### A. Tối ưu GPU (RTX 3050 6 GB)
1. **TensorRT / ONNX Runtime + FP16:**
   - Chuyển các model (`DocLayout-YOLO`, `PaddleOCR`, `RapidTable`, `UniMERNet`) từ PyTorch thuần sang **TensorRT** hoặc **ONNX Runtime (CUDA EP)** ở độ chính xác **FP16**.
   - Tận dụng tối đa **Tensor Cores** của kiến trúc Ampere, thường giúp tăng tốc **1.8x – 3x** và giảm thêm VRAM.
2. **Dynamic Batching (Gom lô thông minh):**
   - Thay vì gọi GPU xử lý từng công thức hoặc từng dòng chữ lẻ tẻ (tốn overhead giao tiếp CPU $\leftrightarrow$ GPU), gom tất cả vùng `Formula` / `Text` trong 1–2 trang thành một batch để GPU xử lý song song trong 1 lần gọi.
3. **Giữ Model thường trú trên VRAM (Model Warm-up):**
   - Load sẵn toàn bộ pipeline vào VRAM (~2.5–4 GB) ngay khi mở app, tránh việc load/unload model liên tục giữa các trang.

### B. Tận dụng tối đa CPU đa nhân & RAM (Async Producer-Consumer)
1. **Chạy song song CPU và GPU (Pipelining):**
   - **CPU Workers (đa luồng/đa tiến trình):** Render sẵn trang PDF $N+1, N+2$ bằng `PyMuPDF`, crop ảnh, chạy `pandoc` (`LaTeX` $\rightarrow$ `OMML`), và build file `.docx`.
   - **GPU Worker:** Chỉ tập trung chạy inference AI cho trang $N$. Nhờ đó GPU **không bao giờ phải chờ CPU**.
2. **Fast-path cho Native PDF:**
   - Với các trang PDF có sẵn text vector sạch, CPU extract text trực tiếp trong vài mili-giây và **bỏ qua hoàn toàn OCR trên GPU**.

### C. Tận dụng GTX 1060 6 GB (Chỉ khi xử lý hàng loạt lớn)
- Nếu bạn thường xuyên convert **tài liệu rất dài (50–200+ trang)** hoặc **nhiều file cùng lúc**, có thể chạy mô hình **2-GPU Worker Queue**:
  - `Worker 1 (RTX 3050)` và `Worker 2 (GTX 1060)` cùng rút trang từ một hàng đợi (Queue) chung. RTX 3050 sẽ tự động xử lý nhanh hơn và lấy nhiều trang hơn, còn GTX 1060 phụ gánh thêm ~30–40% lưu lượng.

### D. Tận dụng 32 GB RAM hệ thống (Trong kiến trúc CPU + GPU)
32 GB RAM là mức rất dồi dào và giúp loại bỏ hoàn toàn nút thắt ổ cứng (Disk I/O) cũng như tăng tốc truyền dữ liệu lên GPU:
1. **Xử lý hoàn toàn trên RAM (In-Memory Pipeline):**
   - Mỗi trang PDF render ở 300 DPI tốn khoảng ~25–35 MB RAM (dạng raw array). Với 32 GB RAM, hệ thống có thể **buffer trước 50–200 trang** (cùng toàn bộ ảnh crop bảng, công thức, đồ thị) ngay trong RAM thay vì ghi file tạm ra ổ cứng rồi đọc lại.
2. **CUDA Pinned Memory (`pin_memory=True`):**
   - Dùng một phần RAM làm vùng đệm cố định (page-locked memory) để truyền dữ liệu ảnh từ RAM $\rightarrow$ VRAM nhanh hơn (DMA trực tiếp), giảm độ trễ chờ của GPU.
3. **Đa tiến trình CPU không lo thiếu RAM:**
   - Thoải mái chạy 4–8 CPU workers song song cho các tác vụ nặng CPU như render `PyMuPDF`, gọi `pandoc` (`LaTeX` $\rightarrow$ `OMML`), và dựng XML cho `python-docx`.

---

## 9. Sơ đồ khối tối ưu (CPU + 32 GB RAM + GPU) & Ước lượng cho file < 50 trang

### Sơ đồ khối (Dual Output: Word + Markdown)

```mermaid
flowchart TD
    A["Input: File PDF (< 50 trang)"] --> B["CPU Pool (PyMuPDF)<br/>Render 300 DPI + Check Text Layer"]
    B --> C["In-Memory Buffer (32 GB RAM)<br/>Pinned Memory + Zero Disk I/O"]

    C --> D["GPU Worker (RTX 3050 6 GB - TensorRT/ONNX FP16)"]
    subgraph GPU ["Xử lý AI trên GPU (Dynamic Batching)"]
        D1["DocLayout-YOLO<br/>(Phân tích bố cục)"] --> D2["PaddleOCR / RapidTable / UniMERNet<br/>(Text, Table HTML, Formula LaTeX)"]
    end
    D --> D1

    D2 --> E["Intermediate AST (JSON trong RAM)<br/>(Text + HTML Table + LaTeX + Cropped Figures)"]

    E -->|"Nhánh 1: Cho người dùng"| F1["CPU: pandoc + python-docx<br/>(LaTeX -> OMML, dựng bảng/ảnh)"]
    E -->|"Nhánh 2: Cho AI Agent"| F2["CPU: Markdown Formatter<br/>(Text + MD Table + LaTeX $...$ + Link ảnh)"]

    F1 --> G1["Output 1: File Word (.docx)"]
    F2 --> G2["Output 2: File Markdown (.md) + thư mục images/"]
```

### Ước lượng hiệu năng cho file dưới 50 trang
Khi áp dụng đầy đủ **TensorRT/ONNX FP16 + Dynamic Batching + Async CPU/GPU + In-Memory 32 GB RAM**:
- **File Scan / Hỗn hợp nặng (nhiều bảng, công thức):** ~**0.8 – 1.8 giây / trang** $\rightarrow$ File 50 trang mất khoảng **40 – 90 giây**.
- **File Native PDF (text vector sạch, ít công thức/ảnh):** ~**0.1 – 0.4 giây / trang** $\rightarrow$ File 50 trang mất khoảng **5 – 20 giây**.
- **RAM tiêu thụ:** ~**1.5 – 3 GB** (rất nhỏ so với 32 GB RAM).
- **VRAM tiêu thụ:** ~**2.5 – 3.8 GB** (an toàn trên RTX 3050 6 GB).

---

## 10. Nếu đưa dữ liệu cho AI Agent: Có cần xuất thêm Markdown (`.md`) không?

**Câu trả lời: RẤT NÊN CÓ.**

### Lý do:
1. **Word (`.docx`) không thân thiện với Agent:** `.docx` là file nén ZIP chứa nhiều file XML phức tạp. Agent không thể đọc trực tiếp `.docx` mà phải dùng tool trích xuất lại, dễ làm hỏng cấu trúc bảng hoặc mất công thức OMML.
2. **Markdown (`.md`) là chuẩn giao tiếp tốt nhất cho LLM/Agent:**
   - Giữ nguyên cấu trúc phân cấp (`#`, `##`), bảng biểu (`| col1 | col2 |`), và **giữ nguyên công thức LaTeX** (`$...$`, `$$...$$`) mà LLM hiểu rất tốt.
   - Tiết kiệm token tối đa so với XML/HTML.
3. **Chi phí tạo thêm `.md` gần như bằng 0:**
   - Vì pipeline đã có sẵn **Intermediate AST (JSON)** chứa text, bảng và LaTeX ở bước giữa, việc xuất song song cả `.docx` và `.md` chỉ tốn thêm **vài mili-giây trên CPU**, không phải chạy lại AI trên GPU.

---

## 11. Rà soát những gì còn thiếu trước khi bắt đầu code

Qua kiểm tra thực tế máy tính và đối chiếu với bản thiết kế hiện tại, dự án cần bổ sung/chốt rõ **3 nhóm hạng mục** sau trước khi viết dòng code đầu tiên:

### A. Thiếu về Môi trường & Công cụ trên máy (Đã kiểm tra thực tế)
1. **Phiên bản Python phù hợp (Rất quan trọng):**
   - Máy hiện tại đang dùng mặc định **Python 3.14.7**. Nhiều thư viện AI/OCR lõi (`PyTorch CUDA`, `PaddlePaddle/PaddleOCR`, `TensorRT`) chưa hỗ trợ ổn định trên 3.14.
   - **Cần có:** Tạo môi trường ảo `.venv` riêng bằng **Python 3.11 hoặc 3.12** (có thể dùng `uv 0.12.13` đã cài sẵn trên máy).
2. **Thư viện AI, PDF & Word:**
   - Hiện máy mới có `onnxruntime` (CPU), **chưa có** `torch` (CUDA), `onnxruntime-gpu`, `pymupdf`, `python-docx`, `doclayout-yolo`, `paddleocr`, `rapid-table`, `unimernet`/`texify`.
   - Lưu ý khi dùng `onnxruntime-gpu` trên Windows cần đi kèm đúng thư viện **CUDA/cuDNN DLL** (bộ Python wheel hoặc CUDA Toolkit).
3. **Công cụ chuyển đổi `LaTeX` $\rightarrow$ `OMML` (MathText Word):**
   - Máy **chưa cài `pandoc`** trong `PATH`.
   - Cần quyết định cài `pandoc` hoặc dùng phương án thuần Python (`latex2mathml` + file XSLT `MML2OMML.xsl` của Microsoft Office).
4. **Model Weights:**
   - Chưa tải các bộ trọng số AI local (ước tính khoảng **2 – 4 GB** dung lượng ổ đĩa cho Layout + OCR + Table + Formula).

### B. Thiếu các Quyết định Thiết kế (Chưa chốt trong Brainstorm)
1. **Giao diện người dùng (App Interface):**
   - Chưa chốt app sẽ chạy dưới dạng **CLI** (dòng lệnh), **Desktop App** (kéo thả file bằng PySide6/CustomTkinter), hay **Local Web UI** (FastAPI + giao diện web / Gradio).
2. **Chốt 1 bộ Model cụ thể (thay vì các phương án "hoặc") & Chiến lược tái sử dụng:**
   - Cần chốt đích danh từng module: Ví dụ OCR tiếng Việt chọn `PaddleOCR` hay `VietOCR`/`Surya`; Công thức chọn `UniMERNet` hay `Texify`.
   - Cần quyết định: **Tự lắp ghép pipeline riêng** (tối ưu gọn nhẹ & tốc độ tối đa) hay **tận dụng lõi `MinerU (Magic-PDF)`** rồi tự viết module xuất `.docx` (OMML + Table).
3. **Định nghĩa chuẩn `Intermediate AST (JSON)`:**
   - Chưa chốt cấu trúc dữ liệu chung ở bước giữa (quy định rõ các field cho `Paragraph`, `Heading`, `InlineFormula`, `BlockFormula`, `Table`, `Figure`, `Caption`, `ReadingOrder`) để hai nhánh `.docx` và `.md` dùng chung.
4. **Quy ước tái tạo bố cục Word (`.docx` Spec):**
   - Cách xử lý trang **nhiều cột** (giữ 2 cột hay dàn thành 1 cột).
   - Cách xử lý **Header / Footer / Số trang** (loại bỏ để tránh xen vào giữa văn bản hay giữ lại).
   - Quy chuẩn **công thức inline** (ghép nhiều đoạn text + `w:oMath` trên cùng một dòng đoạn văn).

### C. Thiếu Bộ dữ liệu kiểm thử & Khảo sát mẫu (Test Set)
1. **Chưa khảo sát file mẫu hiện có:** Chưa kiểm tra `NHÓM 02-TNVL2-TIẾT 7.pdf` (là PDF vector hay scan, có bao nhiêu trang, công thức, bảng).
2. **Thiếu tập PDF test đại diện:** Cần chuẩn bị thêm 3–5 mẫu PDF khác nhau (1 file scan mờ, 1 file 2 cột nhiều công thức, 1 file nhiều bảng gộp ô phức tạp, 1 file nhiều đồ thị) để benchmark độ chính xác và tốc độ khi chọn model.

---

## 12. Các quyết định thiết kế đã chốt (Sẵn sàng trước khi code)

1. **Môi trường phát triển:**
   - Tạo môi trường ảo `.venv` riêng với **Python 3.12.14** (qua `uv`), tách biệt với Python 3.14 hệ thống để tương thích tối đa với hệ sinh thái PyTorch CUDA / PaddleOCR / ONNX Runtime.
   - Cài đặt **Pandoc** phục vụ chuyển đổi chuẩn `LaTeX` $\rightarrow$ `OMML` (Equation gốc trong Word).
2. **Giao diện người dùng (Desktop App):**
   - Cửa sổ Desktop (dùng `PySide6` hoặc `CustomTkinter`) cho phép **Browse file PDF input** và **chọn thư mục / đường dẫn file output**.
3. **Hướng kiến trúc & Hiệu năng:**
   - Chọn phương án **hiệu năng cao hơn**: Tự lắp ghép pipeline tối ưu (`DocLayout-YOLO` + `PaddleOCR` + `RapidTable` + `UniMERNet`) chạy **TensorRT / ONNX Runtime FP16 + Dynamic Batching + In-Memory 32 GB RAM**.
4. **Định dạng đầu ra mặc định:**
   - Mặc định xuất **`.docx`** (có tùy chọn tích thêm xuất `.md` cho AI Agent).
5. **Quy tắc lọc nhiễu (Noise Filtering):**
   - Tự động **lược bỏ Header, Footer, Số trang, Watermark và Dấu chìm** có sẵn trong PDF để file Word sạch sẽ, liền mạch.
6. **Dữ liệu kiểm thử ban đầu:**
   - Dùng trực tiếp file báo cáo mẫu `NHÓM 02-TNVL2-TIẾT 7.pdf` làm chuẩn test đầu tiên.
