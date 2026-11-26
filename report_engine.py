"""体检报告文本提取：PDF 优先按文字层解析，图片/扫描件走本地 Tesseract OCR。"""
import io

import pdfplumber
import pytesseract
from PIL import Image

OCR_LANGS = "chi_sim+eng"


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def _extract_text_from_image(file_bytes: bytes) -> str:
    image = Image.open(io.BytesIO(file_bytes))
    return pytesseract.image_to_string(image, lang=OCR_LANGS).strip()


def extract_report_text(file_bytes: bytes, filename: str) -> str:
    """返回提取到的文本；PDF 没有可提取文字层（扫描件）时返回空字符串，由调用方提示用户改传图片。"""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "pdf":
        return _extract_text_from_pdf(file_bytes)
    return _extract_text_from_image(file_bytes)
