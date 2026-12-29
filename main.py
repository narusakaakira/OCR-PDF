from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _configure_runtime_env() -> None:
    """Expose PyTorch's bundled CUDA 12 / cuDNN 9 DLLs to ONNX Runtime on Windows."""
    project_root = Path(__file__).resolve().parent
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / "models" / ".yolo_config"))

    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.is_dir():
        torch_lib_str = str(torch_lib)
        os.environ["PATH"] = torch_lib_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib_str)


def main() -> None:
    _configure_runtime_env()

    parser = argparse.ArgumentParser(description="Local GPU PDF to Word OCR Converter")
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode")
    parser.add_argument("--input", "-i", type=str, help="Input PDF path (CLI mode)")
    parser.add_argument("--output", "-o", type=str, help="Output DOCX path or folder (CLI mode)")
    parser.add_argument("--md", action="store_true", help="Also export Markdown for AI Agents")
    args = parser.parse_args()

    if args.cli:
        if not args.input:
            parser.error("--input is required when using --cli")
        from src.pipeline import ConversionPipeline

        in_path = Path(args.input)
        if args.output:
            out_arg = Path(args.output)
            out_docx = str(out_arg / f"{in_path.stem}.docx") if out_arg.is_dir() else str(out_arg)
        else:
            out_docx = str(in_path.with_suffix(".docx"))

        pipeline = ConversionPipeline(dpi=250)
        docx_path, md_path, elapsed = pipeline.convert(
            pdf_path=args.input,
            output_docx_path=out_docx,
            export_markdown=args.md,
            progress_cb=lambda c, t, m: print(f"[{c}/{t}] {m}"),
        )
        print(f"Done in {elapsed:.2f}s -> DOCX: {docx_path}" + (f" | MD: {md_path}" if md_path else ""))
        return

    from PySide6.QtWidgets import QApplication
    from src.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
