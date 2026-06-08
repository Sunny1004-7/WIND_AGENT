"""
使用本机 Microsoft Word（COM）将 .docx 另存为 .pdf。
仅 Windows + 已安装 Word + pywin32 时可用；失败时返回 None，不抛异常以免阻断主流程。
"""
from __future__ import annotations

import sys
from pathlib import Path

# Word VBA: wdFormatPDF = 17
_WD_FORMAT_PDF = 17


def docx_to_pdf(docx_path: Path, pdf_path: Path | None = None) -> Path | None:
    """
    将 docx 转为 pdf。pdf_path 缺省为与 docx 同目录同名 .pdf。
    成功返回 pdf 路径；无法转换（非 Windows、无 pywin32、无 Word、COM 错误）返回 None。
    """
    docx_path = docx_path.resolve()
    if not docx_path.is_file():
        return None
    if pdf_path is None:
        pdf_path = docx_path.with_suffix(".pdf")
    else:
        pdf_path = pdf_path.resolve()

    if sys.platform != "win32":
        print("跳过 PDF 导出：当前非 Windows，需 Word COM。", file=sys.stderr)
        return None

    try:
        import win32com.client  # type: ignore
    except ImportError:
        print("跳过 PDF 导出：未安装 pywin32（pip install pywin32）。", file=sys.stderr)
        return None

    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        doc = word.Documents.Open(str(docx_path), ReadOnly=True)
        if pdf_path.exists():
            pdf_path.unlink()
        doc.SaveAs2(str(pdf_path), FileFormat=_WD_FORMAT_PDF)
        doc.Close(SaveChanges=False)
        doc = None
        return pdf_path
    except Exception as e:
        print(f"跳过 PDF 导出：{e}", file=sys.stderr)
        return None
    finally:
        if doc is not None:
            try:
                doc.Close(SaveChanges=False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
