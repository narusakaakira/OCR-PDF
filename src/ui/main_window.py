from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.pipeline import ConversionPipeline


class _ConvertWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(str, str, float)
    failed = Signal(str)

    def __init__(
        self,
        pipeline: ConversionPipeline,
        pdf_path: str,
        output_docx: str,
        export_md: bool,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.pdf_path = pdf_path
        self.output_docx = output_docx
        self.export_md = export_md

    def run(self) -> None:
        try:
            docx_out, md_out, elapsed = self.pipeline.convert(
                pdf_path=self.pdf_path,
                output_docx_path=self.output_docx,
                export_markdown=self.export_md,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished_ok.emit(str(docx_out), str(md_out) if md_out else "", elapsed)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PDF to Word OCR ")
        self.resize(720, 480)

        self.pipeline = ConversionPipeline(dpi=250)
        self.worker: Optional[_ConvertWorker] = None
        self.last_output_dir: Optional[str] = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        # Input PDF row
        layout.addWidget(QLabel("File PDF đầu vào:"))
        in_row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Chọn file .pdf cần chuyển đổi...")
        btn_in = QPushButton("Browse Input...")
        btn_in.clicked.connect(self._browse_input)
        in_row.addWidget(self.input_edit)
        in_row.addWidget(btn_in)
        layout.addLayout(in_row)

        # Output folder row
        layout.addWidget(QLabel("Thư mục lưu kết quả:"))
        out_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Chọn thư mục chứa file kết quả (mặc định cùng thư mục PDF)...")
        btn_out = QPushButton("Chọn thư mục...")
        btn_out.clicked.connect(self._browse_output)
        out_row.addWidget(self.output_edit)
        out_row.addWidget(btn_out)
        layout.addLayout(out_row)

        # Options
        self.chk_markdown = QCheckBox("Xuất thêm file Markdown (.md) + ảnh để dùng cho AI Agent")
        self.chk_markdown.setChecked(False)
        layout.addWidget(self.chk_markdown)

        note_lbl = QLabel(
            "Mặc định: xuất .docx | Tự động lọc Header, Footer, Số trang, Watermark / Dấu chìm."
        )
        note_lbl.setStyleSheet("color: #555;")
        layout.addWidget(note_lbl)

        # Action buttons
        act_row = QHBoxLayout()
        self.btn_convert = QPushButton("Chuyển đổi sang Word")
        self.btn_convert.setMinimumHeight(38)
        self.btn_convert.clicked.connect(self._start_convert)

        self.btn_open_folder = QPushButton("Mở thư mục kết quả")
        self.btn_open_folder.setMinimumHeight(38)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._open_output_folder)

        act_row.addWidget(self.btn_convert, stretch=2)
        act_row.addWidget(self.btn_open_folder, stretch=1)
        layout.addLayout(act_row)

        # Progress & Log
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box)

        self.setCentralWidget(root)

    def _browse_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file PDF",
            str(Path.cwd()),
            "PDF Files (*.pdf)",
        )
        if path:
            self.input_edit.setText(path)
            if not self.output_edit.text().strip():
                self.output_edit.setText(str(Path(path).parent))

    def _browse_output(self) -> None:
        current = self.output_edit.text().strip() or str(Path.cwd())
        folder = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu kết quả",
            current,
        )
        if folder:
            self.output_edit.setText(folder)

    def _start_convert(self) -> None:
        pdf_path = self.input_edit.text().strip()
        out_dir_str = self.output_edit.text().strip()

        if not pdf_path or not Path(pdf_path).exists():
            QMessageBox.warning(self, "Thiếu file đầu vào", "Vui lòng chọn file PDF hợp lệ.")
            return

        pdf_p = Path(pdf_path)
        out_dir = Path(out_dir_str) if out_dir_str else pdf_p.parent
        # If user typed a .docx path manually, handle gracefully by taking its directory or exact path
        if out_dir.suffix.lower() == ".docx":
            out_path = str(out_dir)
        else:
            out_path = str(out_dir / f"{pdf_p.stem}.docx")
            if not out_dir_str:
                self.output_edit.setText(str(out_dir))

        self.btn_convert.setEnabled(False)
        self.btn_open_folder.setEnabled(False)
        self.progress_bar.setValue(0)
        self.log_box.clear()
        self._append_log(f"Bắt đầu xử lý: {pdf_path}")

        self.worker = _ConvertWorker(
            pipeline=self.pipeline,
            pdf_path=pdf_path,
            output_docx=out_path,
            export_md=self.chk_markdown.isChecked(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_progress(self, curr: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(curr)
        self._append_log(msg)

    def _on_finished(self, docx_path: str, md_path: str, elapsed: float) -> None:
        self.btn_convert.setEnabled(True)
        self.last_output_dir = str(Path(docx_path).parent)
        self.btn_open_folder.setEnabled(True)
        self._append_log(f"Đã tạo Word: {docx_path}")
        if md_path:
            self._append_log(f"Đã tạo Markdown: {md_path}")
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Chuyển đổi thành công trong {elapsed:.2f} giây!\nFile: {docx_path}",
        )

    def _on_failed(self, err: str) -> None:
        self.btn_convert.setEnabled(True)
        self._append_log(f"LỖI: {err}")
        QMessageBox.critical(self, "Lỗi chuyển đổi", err)

    def _open_output_folder(self) -> None:
        if self.last_output_dir and Path(self.last_output_dir).exists():
            os.startfile(self.last_output_dir)

    def _append_log(self, msg: str) -> None:
        self.log_box.append(msg)
