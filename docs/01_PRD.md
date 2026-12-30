# 01. Product Requirements Document (PRD)

## 1. Tổng quan sản phẩm
Ứng dụng Desktop chạy hoàn toàn local trên máy tính cá nhân (tối ưu cho cấu hình **Intel Core i7-13700F 16 nhân / 24 luồng** + **NVIDIA RTX 3050 6 GB VRAM** + **32 GB RAM**) để chuyển đổi nhanh các sách chuyên khảo, giáo trình và báo cáo kỹ thuật **PDF** (kể cả file lớn 150–200+ trang nhiều công thức toán) sang **Word (`.docx`)** và **Markdown (`.md`)** với độ trung thực cao.

## 2. Yêu cầu chức năng (Functional Requirements)

### FR-01: Giao diện Desktop đơn giản (`PySide6`)
- Cửa sổ chọn file PDF đầu vào (**Browse Input File**).
- Chọn đường dẫn / thư mục lưu file đầu ra (**Browse Output**).
- Tùy chọn định dạng xuất: **Mặc định là `.docx`**, có checkbox tùy chọn xuất thêm **`.md`** (kèm thư mục `images/`) để phục vụ AI Agent.
- Hiển thị tiến trình xử lý theo từng trang (Progress Bar + Log trạng thái) và nút Mở thư mục kết quả sau khi xong.

### FR-02: Chuyển đổi chuẩn xác các thành phần phức tạp
- **Văn bản & Tiêu đề:** Giữ đúng cấu trúc phân cấp (`H1`..`H4` theo cấp mục và cỡ chữ, đoạn văn, danh sách, mục lục có chấm dẫn), hỗ trợ tiếng Việt có dấu + tiếng Anh + ký hiệu kỹ thuật.
- **Bảng (PDF $\rightarrow$ Word Table Cell-level Hybrid):** Tái tạo thành bảng gốc trong Word, giữ đúng số dòng, số cột, các ô gộp (`rowspan`, `colspan`), chỉ số `<sub>`/`<sup>` và công thức toán `w:oMath` bên trong từng ô.
- **Công thức toán (PDF $\rightarrow$ Word MathText / OMML):** Nhận diện cả công thức khối, công thức nội dòng (inline) và công thức trong bảng sang LaTeX sạch; tự động tách phần chú thích tiếng Việt nằm chung dòng công thức, ghép số thứ tự công thức `(1.12)` nằm cùng hàng, và chuyển đổi thành **Equation gốc (`w:oMath`)** đã kiểm định trong Word (có `fallback_text` cho inline và ảnh `300 DPI` dự phòng cho khối công thức để không bao giờ sinh lỗi XML hay ô vuông rỗng `□`).
- **Ảnh & Đồ thị (PDF $\rightarrow$ Word Image):** Tách riêng vùng ảnh/đồ thị ở độ phân giải cao (250–300 DPI) và chèn đúng vị trí kèm chú thích (Caption).

### FR-03: Lọc nhiễu tự động (Noise Filtering)
- Tự động nhận diện và **lược bỏ**:
  - Header (tiêu đề đầu trang lặp lại).
  - Footer (chân trang lặp lại).
  - Số trang (Page numbers).
  - Watermark / Dấu chìm (chữ mờ chéo trang hoặc ảnh nền lặp lại).

## 3. Yêu cầu phi chức năng (Non-Functional Requirements)
- **Hiệu năng mục tiêu (Kiến trúc Phương án B trên `i7-13700F + RTX 3050 6 GB`):**
  - **Tài liệu kỹ thuật Digital / Hybrid (có text layer + nhiều công thức toán & hình vẽ):** ~**0.25 – 0.6 giây/trang** (~**45 – 110 giây** cho tài liệu dày **181 trang**).
  - **Tài liệu kỹ thuật PDF Scan 100% (Tiếng Việt + công thức + bảng):** ~**0.8 – 1.4 giây/trang** (~**2.5 – 4.2 phút** cho tài liệu **181 trang**).
  - **PDF Vector văn bản thuần (Fast-path, ít công thức):** ~**0.05 – 0.15 giây/trang**.
- **Tài nguyên & Cân bằng tải phần cứng:**
  - VRAM tiêu thụ đỉnh ổn định ở mức **~2.8 – 4.2 GB / 6.0 GB** (an toàn tuyệt đối trên RTX 3050 6 GB, có cơ chế tự giảm batch size nếu gặp trang cực dày công thức).
  - Không để bất kỳ model AI nào nghẽn 100% trên CPU làm GPU đứng chờ; CPU đa nhân (`i7-13700F`) chỉ đảm nhận tiền xử lý song song (render PDF + lọc watermark OpenCV C++) và hậu xử lý dựng file.
  - Tận dụng In-Memory buffer trên 32 GB RAM (không ghi ảnh trang tạm ra ổ cứng).
- **Hoạt động Offline:** Toàn bộ trọng số model (`DocLayout-YOLO`, `UniMERNet-Base` / `UniMERNet-Small`, `PP-OCRv4_det`, `VietOCR`, `SLANet-plus`) được cache local trong dự án, không phụ thuộc API đám mây.

## 4. Tiêu chí nghiệm thu (Acceptance Criteria)
1. Chạy thành công trên cả file báo cáo ngắn (`NHÓM 02-TNVL2-TIẾT 7.pdf`) lẫn giáo trình kỹ thuật dày (~181 trang như *Lý thuyết mạch*), mở được file `.docx` kết quả bằng Microsoft Word không báo lỗi XML.
2. Bảng trong `.docx` là bảng Word thật, chỉnh sửa được nội dung từng ô (bao gồm tiếng Việt có dấu trên trang scan).
3. Công thức toán kỹ thuật phức tạp (phân số tầng, tích phân, ma trận, ký hiệu mạch/vật lý) nhận diện bằng `UniMERNet` và nhúng thành MathText (`w:oMath` OMML) chỉnh sửa được trong Word.
4. Không còn dính số trang, header/footer hoặc dấu chìm trong nội dung chính.
5. Trong quá trình chạy, GPU RTX 3050 đạt mức tải cao ổn định thay vì CPU bị ghim 100% ở khâu giải mã công thức.
