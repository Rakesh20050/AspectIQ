"""PDF utilities for AspectIQ bulk review analysis."""
from __future__ import annotations

import io
import re
from typing import Any

from pypdf import PdfReader


_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
]


def extract_pdf_text(uploaded_file: Any) -> str:
    """Extract text from an uploaded PDF file-like object."""
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        data = uploaded_file.read() if hasattr(uploaded_file, "read") else uploaded_file.getvalue()
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text:
                parts.append(text)
        result = "\n".join(parts).strip()
        if not result:
            raise ValueError("Could not extract text from PDF (no readable text found).")
        return result
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not extract text from PDF: {e}") from e


def _is_page_number(line: str) -> bool:
    return any(p.match(line) for p in _PAGE_NUMBER_PATTERNS)


def split_reviews_from_text(text: str) -> list[str]:
    """Split PDF-extracted text into individual review strings."""
    if not text:
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not _is_page_number(ln)]
    cleaned = "\n".join(lines)
    chunks = [c.strip() for c in re.split(r"\n\s*\n+", cleaned) if c.strip()]
    if len(chunks) < 2:
        chunks = [c.strip() for c in cleaned.split("\n") if c.strip()]
    reviews = []
    for chunk in chunks:
        collapsed = re.sub(r"\s+", " ", chunk).strip()
        if len(collapsed) >= 20:
            reviews.append(collapsed)
    return reviews


if __name__ == "__main__":
    assert len(split_reviews_from_text("A" * 100 + "\n\n" + "B" * 100)) == 2
    assert split_reviews_from_text("") == []
    assert split_reviews_from_text("short\nPage 1 of 2\n") == []
    print("pdf_utils self-test OK")