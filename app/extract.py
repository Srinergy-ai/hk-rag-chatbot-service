from __future__ import annotations

import io


def extract_document_text(file_name: str, mime_type: str, data: bytes) -> str:
    lower_name = (file_name or "").lower()
    mime = (mime_type or "").lower()

    if mime == "application/pdf" or lower_name.endswith(".pdf"):
        return _extract_pdf(data)
    if (
        mime
        == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or lower_name.endswith(".docx")
    ):
        return _extract_docx(data)
    if mime.startswith("text/") or lower_name.endswith((".txt", ".md", ".markdown")):
        return data.decode("utf-8", errors="replace").strip()

    raise ValueError(f"Unsupported document type: {mime_type or file_name}")


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts).strip()


def _extract_docx(data: bytes) -> str:
    from docx import Document

    document = Document(io.BytesIO(data))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    return "\n\n".join(parts).strip()
