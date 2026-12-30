# 07. Nhật ký Điều tra Sự cố & Kế hoạch Khắc phục Độ chính xác (Giáo trình Tín hiệu & Hệ thống)

> **Ngày ghi nhận:** 30/12/2026  
> **Đối tượng đối chiếu:**
> - **Input:** `input/tín hiệu hệ thống/698939612-Giao-trinh-Tin-Hiệu-Hệ-Thống.pdf` (`181` trang, PDF xuất từ MS Word có nhúng banner/footer Studocu, `16.892` text spans).
> - **Output lỗi trước khi sửa:** `output/698939612-Giao-trinh-Tin-Hiệu-Hệ-Thống.docx`, `output/698939612-Giao-trinh-Tin-Hiệu-Hệ-Thống.md` và `output/698939612-Giao-trinh-Tin-Hiệu-Hệ-Thống_images/` (`75` ảnh).
> - **Quyết định thiết kế đã chốt:**
>   1. **Tối ưu tốc độ đi kèm độ chính xác tối đa** trên cấu hình `i7-13700F + RTX 3050 (6 GB VRAM) + 32 GB RAM`.
>   2. **Giữ nguyên trang bìa**, chỉ lọc bỏ các dòng footer rác ở chân trang và số trang rời.

---

## 1. Tổng hợp Hiện tượng & Thống kê Lỗi Thực tế (`input/` vs `output/`)

1. **Vỡ cây Menu điều hướng (Outline / Navigation Pane) trên cả `.md` và `.docx`:**
   - Cả 7 chương (`CHƯƠNG 1` → `CHƯƠNG 7`) bị hạ xuống cấp `H2` (`##`), còn mọi mục lớn (`1.2`), mục con (`1.2.1`) và mục cháu (`1.1.2.1`) bị ép phẳng về cùng cấp `H3` (`###`).
   - Có `4` câu văn thường bắt đầu bằng ký hiệu tần số $f$ bị giải mã sai thành dấu `# ` đầu dòng (dòng 266, 2349, 2419, 2931 trong `.md`), biến thành **Heading cấp 1 (`H1`)** trùm lên cả các chương phía sau.
   - Thiếu các mục `1.1`, `4.2.3`, `5.2.2`, `BÀI TẬP CHƯƠNG 1` trên Menu; dính ký tự bullet lỗi mã hóa (`### Ê(Á)**...`, `### Ô** Phương pháp 2...`) và `176` thẻ đậm hở khoảng trắng trước dấu đóng (`**LỜI NÓI ĐẦU **`).
2. **Bệt bố cục Trang Mục lục, Danh mục hình vẽ, Danh mục bảng (trang 5–10, 15–17):**
   - Toàn bộ các mục trên mỗi trang mục lục bị nối liền thành **1 đoạn văn ngang duy nhất** không xuống dòng; dấu `*` in nghiêng của các mục cấp 4 nhảy lệch sang số trang dòng trước (`... 2* 1.1.2.1...*`).
3. **Hỏng toàn bộ `25` bảng (Bảng viết tắt, Bảng ký hiệu & Bảng biến đổi toán học Chương 3–6):**
   - Bảng viết tắt & Bảng ký hiệu (trang 11–14): rỗng `56` dòng, các ký hiệu ngắn bị bịa thêm hậu tố tiếng Anh (`ADC` → `ADCERTING`, `FFT` → `FETTING`, `FN` → `FNITTER`, `E` → `Elliness`, `f_j` → `frongers`), ký hiệu 1 chữ (`G`, `m`, `M`) biến mất.
   - Các bảng tính chất & cặp biến đổi Fourier, Laplace, biến đổi z (Bảng 3.1–3.3, 4.1–4.5, Chương 5–6): mất sạch 100% công thức, biến thành `000000001000`, `00000000119`, `wepting`, `jking` hoặc lặp từ `chiến trang theng chiến chiến chiến`.
4. **Hỏng Công thức nội dòng (Inline Math) trên diện rộng (`174` đoạn văn / `148` trên `181` trang):**
   - `9.456` text spans dùng font toán (`CambriaMath`: `8.617`, `SymbolMT`: `839`, `MT-Extra`: `6`) bị biến thành ký tự ASCII rác ngay trong câu văn: `\delta[n]` → `V[.]`, `k` → `(` hoặc `+`, `x(t)` → `,(!)`, `x[n]` → `,[.]`, `R = 1 Ohm` → `g = 1 {hN`, `t_0` → `!0`, `\alpha > 0` → `$ > 0`.
5. **Hỏng Công thức khối (Display Formula — `589` khối):**
   - `46–48 / 589` công thức dài (ma trận trạng thái, tích chập, chuỗi Fourier, hệ phương trình) bị cắt cụt ngang giữa chừng, mất ngoặc đóng `}` và bị in thô chuỗi `$$...$$` ra mặt trang Word thay vì chèn ảnh công thức gốc.
   - Các công thức ngắn như `(1.39)`, `(1.40)` trang 33 và `(1.55)` trang 39 bị mất vế dưới của ngoặc hệ phương trình `{` hoặc mất phân số `\frac{1}{R}`.
   - `19` công thức chứa `\operatorname* { l i m }` kèm nhiều dấu `|` trị tuyệt đối không render được trên trình đọc `MDViewer` (hiện thô mã LaTeX ở `(1.55)`, `(1.56)`).
   - `7` đoạn văn tiếng Việt / sơ đồ bị khoanh nhầm là `isolate_formula`, sinh ra chuỗi `\mathrm { D a o ~ n g u g c ... }` hoặc `\overbrace{\phantom{...}}`.
6. **Sót dòng bản quyền chân trang Studocu:**
   - Còn lọt các dòng `Downloaded by 22022173... lOMoARcPSD|20649517` ở chân một số trang.

---

## 2. Chẩn đoán Nguyên nhân gốc & Đánh giá Đánh đổi Hiệu năng (`< 100s`) vs Độ chính xác

Dự án chạy xong 181 trang dưới 100 giây nhưng trả giá đắt về độ chính xác do **4 lối tắt hiệu năng** cộng với **các lỗi logic xử lý chuỗi/tiền xử lý ảnh**:

| STT | Thành phần & Vị trí mã nguồn | Nguyên nhân gốc | Bản chất (Lỗi logic `0s` hay Đánh đổi tốc độ) |
| :-: | :--- | :--- | :--- |
| 1 | `src/pipeline.py` (`heading_level`, `_merge_native_spans`) & `src/builders/md_builder.py` | Cỡ chữ PDF thực tế là `15.96pt` (`< 16`) và `12.96pt` (`< 13`) làm tụt cấp Heading; `_merge_native_spans` thay mọi ngắt dòng bằng dấu cách `" "` làm bệt trang Mục lục; không trim space trong `**...**` và không escape `# ` đầu đoạn văn. | **Lỗi logic thuần túy (`+0s` khi sửa)** |
| 2 | `src/core/pdf_loader.py` (`_is_garbled_text`) | Các font subset `VJVQPM+CambriaMath` trong PDF có `encoding == ''` và thiếu `ToUnicode` CMap (mã hóa thứ tự glyph từ `0x21 '!'` trở đi). `_is_garbled_text` chỉ kiểm tra `\ufffd` và mã `< 32` nên bỏ lọt 100% qua Fast-path `0ms`. | **Đánh đổi Fast-path quá đà** (Cần tách OCR riêng cụm span toán lỗi) |
| 3 | `src/ai/formula.py` (`max_seq_len=256`, `_preprocess_crop`) & `src/pipeline.py` | Khóa trần `256` token để ép batch GPU nhanh làm cụt 48 công thức dài; `_preprocess_crop` cắt sát mép mực `0px` + pad **viền đen `fill=0`** + chuẩn hóa xám `0.7931` trái với chuẩn `VariableDonut` (`pad=255` trắng + RGB ImageNet); `if not latex:` làm mất `image_bytes` dự phòng khi LaTeX cụt ngoặc; bản `unimernet_small` yếu trên hệ phương trình `{` kiểu Word. | **Vừa lỗi tiền xử lý (`0s`), vừa ép trần token & kích thước model** |
| 4 | `src/ai/ocr_text.py` (`_WIDTH_TIERS`) & `src/ai/table.py` (`TableRecognizer`) | Pad trắng bên phải ảnh ngắn lên tối thiểu `128px` cho `vgg_seq2seq` không có padding mask gây bịa hậu tố `ADCERTING`; nhánh `TABLE` bỏ qua `native_spans` sạch và ép mọi ô công thức toán trong bảng đi qua `VietOCR` (không có từ vựng LaTeX) thay vì `UniMERNet`. | **Vừa lỗi bucketing (`0s`), vừa thiếu nhánh Math trong bảng** |

---

## 3. Kế hoạch Khắc phục 4 Phase (Tối ưu Tốc độ + Độ chính xác Tối đa)

### Chiến lược giữ tốc độ cao (~110 – 145 giây / 181 trang) khi bật độ chính xác tối đa
1. **Nâng lên `wanderkid/unimernet` (Base, BF16 + KV-cache) kèm RAM Perceptual Hash Cache (`16x32`):** Các ký hiệu inline lặp lại hàng trăm lần ($x(t)$, $x[n]$, $\delta[n]$, $u(t)$, $\omega_0$) chỉ giải mã GPU đúng **1 lần đầu**, các lần sau lấy từ RAM trong `< 0.02ms` (giảm ~55–70% số lượt gọi GPU inline).
2. **3 tầng `max_new_tokens` & `batch_size` động theo chiều cao/diện tích ảnh công thức:**
   - **Tầng 1 (Inline math & ký hiệu bảng nhỏ, `h <= 64px`):** `max_new_tokens = 80`, `batch_size = 32`.
   - **Tầng 2 (Công thức khối 1 dòng, `64px < h < 145px`):** `max_new_tokens = 256`, `batch_size = 16`.
   - **Tầng 3 (Hệ phương trình, ma trận, biến đổi nhiều dòng, `h >= 145px` hoặc diện tích lớn):** `max_new_tokens = 1024`, `batch_size = 8`.
3. **Phẫu thuật cấp Span & Bảng lai cấp Ô (`Cell-level Hybrid`):** Giữ nguyên `0ms` cho 100% chữ tiếng Việt `TimesNewRoman` sạch trong cả đoạn văn lẫn ô bảng; chỉ cắt đưa lên GPU đúng những cụm span/ô chứa font toán lỗi CMap hoặc vùng scan.

### Lộ trình 4 Phase Thực thi

- **Phase 1 — Sửa Bố cục Menu (Outline), Trang Mục lục & Lọc riêng Footer chân trang (`noise_filter.py`, `pipeline.py`, `md_builder.py`):**
  - Giữ nguyên 100% trang bìa; chỉ lọc các dòng footer ở vùng chân trang (`Downloaded by...`, `available free of charge on studocu`, `lOMoARcPSD`, số trang La Mã & Ả Rập rời).
  - Làm tròn cỡ chữ `round(avg_sz, 1)` kết hợp Regex số thứ tự mục (`CHƯƠNG \d+` → `H1`, `1.1` → `H2`, `1.1.1` → `H3`, `1.1.2.1` → `H4`) và tự động nâng các dòng tiêu đề mục in đậm bị YOLO nhận sót làm `PARAGRAPH` lên `HEADING`.
  - Giữ xuống dòng `\n` cho dòng mục lục có chấm dẫn (`... 15`, `... xiii`), danh mục `Hình`/`Bảng`, danh sách gạch đầu dòng.
  - Chuẩn hóa khoảng trắng ngoài `**...**` / `*...*` và escape ký tự `#`, `>` đầu đoạn văn thường trong Markdown.
- **Phase 2 — Nâng cấp `FormulaRecognizer` (`UniMERNet` Base + Chuẩn `VariableDonut` + 3-Tier Dynamic Token + Fallback `.docx`/`.md`):**
  - Chuyển sang `wanderkid/unimernet` (Base) tại `models/unimernet_base/` (fallback an toàn về `unimernet_small` nếu offline).
  - Sửa `_preprocess_crop`: giữ lề trắng an toàn `6px` quanh mực, pad nền trắng `fill=(255, 255, 255)`, chuẩn hóa RGB ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - Tích hợp 3-Tier Dynamic Token (`80 / 256 / 1024`), RAM Hash Cache, chuẩn hóa `\operatorname* { l i m }` → `\lim` cho Markdown, chặn YOLO nhận nhầm đoạn chữ Việt thành công thức, và luôn giữ `image_bytes` dự phòng cho Word khi OMML lỗi.
- **Phase 3 — Sửa `VietOCR` Width Bucketing & Nâng cấp `TableRecognizer` Cell-level Hybrid (`ocr_text.py`, `table.py`, `docx_builder.py`, `md_builder.py`):**
  - Đổi bucketing chiều rộng `VietOCR` sang bước `16px` sát chiều rộng thật (xóa bỏ right-padding trắng dài `128px`).
  - Dựa trên `cell_bboxes` và `logic_points` (`rowspan`, `colspan`) của `RapidTable`, phân luồng từng ô: ô chữ native sạch lấy thẳng từ `native_spans`; ô chứa công thức toán gom vào batch `UniMERNet` để xuất `w:oMath` trong bảng Word và `$...$` trong bảng Markdown; ô chữ scan chạy qua `VietOCR`.
- **Phase 4 — Tách & Batch OCR Công thức nội dòng (`CambriaMath` / `SymbolMT` lỗi CMap) (`pdf_loader.py`, `pipeline.py`):**
  - Phát hiện chính xác các font toán thiếu/hỏng `ToUnicode` CMap từ `page.get_fonts(full=True)` và kiểm tra mẫu ký tự span; đổi thẳng bullet `Wingdings`/`Symbol` đầu dòng thành `•`.
  - Gộp các span toán nội dòng đứng cạnh nhau trên cùng dòng (kể cả chỉ số trên/dưới `7–9pt`) thành 1 `bbox` inline, cắt ảnh đệm trắng `6px`, giải mã qua Tầng 1 `UniMERNet` (có RAM Cache) và gắn lại thành `InlineSpan(is_formula=True, latex=...)` xen giữa các span tiếng Việt gốc.
- **Nghiệm thu:** Kiểm thử tự động trên các trang trọng điểm (Trang bìa `1–2`, Mục lục & Bảng ký hiệu `5–17`, Công thức & Inline math `33`, `39`, Bảng biến đổi Fourier Chương 3, Ma trận Chương 7) và chạy toàn bộ file `181` trang trong `input/` xuất ra `output/`.

---

## 4. Tinh chỉnh Độ chính xác Vòng 2 — Xử lý Rò rỉ LaTeX, Ô vuông `□`, Inline Math & Ghép số thứ tự công thức (Commit `76c4f9e`)

Sau khi rà soát toàn bộ XML của `181` trang `.docx` ở Vòng 1 đối chiếu với PDF gốc, hệ thống ghi nhận thêm 6 nhóm lỗi tinh vi ở tầng chuyển đổi `UniMERNet` $\rightarrow$ `latex2mathml` $\rightarrow$ `OMML` và đã khắc phục triệt để qua 5 hạng mục:

1. **Làm sạch vỏ `\begin{array}` rỗng & Macro rác (`src/ai/formula.py`, `src/builders/math_converter.py`):**
   - Bổ sung `_unwrap_redundant_array` để bóc toàn bộ vỏ `\begin{array}...\end{array}` chỉ chứa 1 ô có nội dung (kể cả khi có hàng rỗng `\\` hay khoảng đệm `\qquad` làm chữ inline bị đội vọt lên khỏi dòng và hở khoảng trắng dài).
   - Chuẩn hóa/loại bỏ các macro định dạng không tương thích XSLT (`\ensuremath`, `\boldmath`, `\textbf`, `\textit`, `\normalfont`, `\allowdisplaybreaks`, `\hfill`, `\intercalmoon`, `\textcent`, `\bbk`, `\Big...`) và khử mẫu lặp ngắn `A \qquad A` (`_deduplicate_repeated_formula`).
2. **Kiểm định chất lượng MathML & OMML (`_has_invalid_omml` trong `src/builders/math_converter.py`):**
   - Phát hiện trường hợp `latex2mathml` không văng lỗi mà biến lệnh lạ thành văn bản `<mtext>\boldmath</mtext>` để ép chuyển sang fallback `Pandoc`.
   - Từ chối mọi cây `<m:oMath>` có phần tử cơ sở `<m:e>` rỗng trước `<m:sSub>`/`<m:sSup>`/`<m:sSubSup>` (nguyên nhân sinh ra ô vuông nét đứt `□` ở các hệ phương trình ngoặc nhọn `\left\{ _0 ^1`), tự động kích hoạt ảnh crop PNG `300 DPI` dự phòng cho khối công thức.
3. **Bảo toàn Ký hiệu Inline & Miễn OCR cho biến chữ cái đơn (`src/pipeline.py`, `src/models/ast_schema.py`):**
   - Biến chữ cái Latin ASCII đơn lẻ (`k`, `m`, `s`...) thuộc font `CambriaMath` được dựng thẳng thành `InlineSpan` toán học (`0ms` GPU), không gửi ảnh crop quá nhỏ qua `UniMERNet`.
   - Thu hẹp biên cắt ngang inline theo ranh giới span liền kề để không liếm vào dấu phẩy/ngoặc kép, đồng thời lưu `fallback_text` trên `InlineSpan` để khôi phục chữ gốc khi kết quả OCR bị rỗng hoặc dính `\phantom`.
4. **Tách chú thích Tiếng Việt khỏi khối công thức (`src/pipeline.py`):**
   - Nới ngưỡng `_is_false_positive_formula_region` và thêm `_split_trailing_vietnamese_from_formula` để cắt riêng phần chú thích tiếng Việt nằm bên phải dòng công thức (như `với m = số nguyên dương`), ngăn `UniMERNet` biến dấu tiếng Việt thành ký tự Hy Lạp.
5. **Ghép số thứ tự công thức cùng hàng (`src/pipeline.py`, `src/builders/docx_builder.py`, `src/builders/md_builder.py`):**
   - Ghép các nhãn số thứ tự rời `(1.12)` vào `ContentBlock.equation_number` của khối công thức cùng tọa độ dọc `y`; dàn trên cùng 1 dòng bằng 2 Tab-stop (giữa trang + sát lề phải) trong `.docx` và `\tag{1.12}` trong `.md`.

### Kết quả đo kiểm XML trên toàn bộ 181 trang `.docx` (Trước $\rightarrow$ Sau Vòng 2)
- **Thời gian chạy toàn trình (`.docx` + `.md`):** `242.28 giây` (`~1.34 giây/trang`, tổng `2.270` Equation `<m:oMath>`).
- **Công thức ghép số thứ tự cùng dòng:** `0` $\rightarrow$ **`446`**
- **Lỗi lộ lệnh LaTeX bên trong hộp Equation (`m:t`):** `82` $\rightarrow$ **`0`**
- **Lỗi ô vuông nét đứt `□` (thiếu biến cơ sở):** `17` $\rightarrow$ **`0`**
- **Lỗi tràn dấu `$` ra mặt chữ (`w:t`):** `6` $\rightarrow$ **`1`**
- **Công thức inline chứa ma trận `<m:m>`:** `191` $\rightarrow$ **`49`** (giảm toàn bộ vỏ `array` 1 phần tử)
- **Công thức inline bị nhân đôi:** `4` $\rightarrow$ **`2`**
