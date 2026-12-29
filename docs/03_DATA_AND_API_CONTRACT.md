# 03. Data Schema & Internal API Contract

Tài liệu này quy định cấu trúc dữ liệu trung gian (**Intermediate AST**) và giao diện hàm/class chuẩn giữa các module trong `src/` để đảm bảo các thành phần ghép nối khớp nhau ngay từ đầu.

---

## 1. Intermediate AST Schema (`src/models/ast_schema.py`)

Mỗi trang PDF sau khi qua bước AI sẽ được chuẩn hóa thành một đối tượng `PageAST`:

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Tuple

class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FORMULA_BLOCK = "formula_block"
    FIGURE = "figure"
    CAPTION = "caption"

@dataclass
class InlineSpan:
    text: str = ""
    is_formula: bool = False      # True nếu là công thức inline ($...$)
    latex: Optional[str] = None
    bold: bool = False
    italic: bool = False

@dataclass
class ContentBlock:
    block_type: BlockType
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) theo pixel ảnh 300 DPI
    reading_order: int                # Thứ tự đọc từ trên xuống, trái qua phải
    heading_level: int = 0            # 1, 2, 3 nếu là HEADING
    spans: List[InlineSpan] = field(default_factory=list)  # Dùng cho PARAGRAPH / HEADING / CAPTION
    html_table: Optional[str] = None  # Dùng cho TABLE
    latex: Optional[str] = None       # Dùng cho FORMULA_BLOCK
    image_bytes: Optional[bytes] = None # PNG bytes (300 DPI) cho FIGURE

@dataclass
class PageAST:
    page_number: int
    width: int
    height: int
    is_native_text: bool              # True nếu đi qua Fast-path
    blocks: List[ContentBlock] = field(default_factory=list)

@dataclass
class DocumentAST:
    source_path: str
    total_pages: int
    pages: List[PageAST] = field(default_factory=list)
```

---

## 2. Internal API Contracts (Interface giữa các module — Phương án B)

### 2.1. Cấu trúc dữ liệu trang nạp sẵn (`src/core/pdf_loader.py`)
```python
@dataclass
class LoadedPage:
    page_number: int
    width: int
    height: int
    image_rgb: np.ndarray                 # Ảnh gốc render 250-300 DPI (dùng để crop FIGURE sắc nét)
    cleaned_rgb: Optional[np.ndarray]     # Ảnh đã khử watermark sẵn trên CPU Producer Pool
    is_native_text: bool                  # True nếu trang có text layer sạch (Fast-path)
    native_spans: List[NativeTextSpan] = field(default_factory=list)
```

### 2.2. Bảng hợp đồng giao tiếp giữa các Module

| Module | Class / Function chính | Input | Output | Ghi chú hiệu năng (Phương án B) |
| :--- | :--- | :--- | :--- | :--- |
| `pdf_loader.py` | `iter_pdf_pages(pdf_path: str, dpi: int = 250, preclean: bool = True)` | Đường dẫn PDF, DPI | `Iterator[LoadedPage]` | Hỗ trợ render + khử watermark song song bằng `ThreadPoolExecutor` trên `i7-13700F` |
| `noise_filter.py` | `suppress_watermark_image(image_rgb: np.ndarray)` | Ảnh RGB toàn trang | Ảnh RGB đã xóa nền mờ | Tối ưu bằng toán tử C++ `cv2` (< 35ms/trang) thay vì mảng tạm NumPy |
| `noise_filter.py` | `filter_layout_noise(regions, page_height)` & `sort_reading_order(regions, page_width)` | `List[LayoutRegion]` | `List[LayoutRegion]` sạch, đúng thứ tự đọc | Lọc Header/Footer/Số trang + sắp xếp XY-cut 1–2 cột |
| `layout.py` | `LayoutAnalyzer.predict_batch(images_rgb: List[np.ndarray], imgsz: int = 1024, batch_size: int = 8)` | Lô ảnh trang `cleaned_rgb` | `List[List[LayoutRegion]]` | Chạy `YOLOv10` FP16 theo batch 4–8 trang/lượt trên `cuda:0` |
| `ocr_text.py` | `TextOCR.recognize_batch(crops_rgb: List[np.ndarray], batch_size: int = 32)` | Danh sách ảnh vùng văn bản scan | `List[str]` (Tiếng Việt chuẩn NFC) | `PP-OCRv4_det` (CUDA) tách dòng + gom batch 32–64 dòng qua `VietOCR` (`vgg_seq2seq` FP16 CUDA) |
| `ocr_text.py` | `TextOCR.recognize_raw(image_rgb: np.ndarray)` | Ảnh vùng bảng | `List[Tuple[box, str, float]]` | Cung cấp tọa độ & chữ Tiếng Việt của từng cell cho `TableRecognizer` |
| `table.py` | `TableRecognizer.recognize(crop_rgb: np.ndarray)` | Ảnh vùng bảng | `Optional[str]` (`html_table`) | `RapidTable` (`SLANet-plus` trên `CUDAExecutionProvider`) giữ `rowspan`/`colspan` |
| `formula.py` | `FormulaRecognizer.recognize_batch(crops_rgb: List[np.ndarray], batch_size: int = 16)` | Danh sách ảnh công thức của nhiều trang | `List[str]` (chuỗi LaTeX sạch) | **`UniMERNet-Small`** (`bfloat16` + KV-cache trên `cuda:0`), tự hạ batch nếu gặp CUDA OOM |
| `math_converter.py` | `latex_to_omml(latex: str, display: bool = True)` | Chuỗi LaTeX | `Optional[etree._Element]` (`w:oMath`) | Có `@lru_cache(maxsize=512)` + kiểm tra cân bằng ngoặc `{}` trước khi gọi fallback `Pandoc` |
| `docx_builder.py` | `DocxBuilder.build(doc_ast: DocumentAST, output_path: str \| Path)` | `DocumentAST`, đường dẫn `.docx` | `Path` tới file `.docx` | Dựng Heading, Paragraph, Bảng Word thật, Equation OMML, Ảnh |
| `md_builder.py` | `MdBuilder.build(doc_ast: DocumentAST, output_md_path: str \| Path)` | `DocumentAST`, đường dẫn `.md` | `Path` tới file `.md` (+ `images/`) | Xuất Markdown + LaTeX `$...$` / `$$...$$` cho AI Agent |
