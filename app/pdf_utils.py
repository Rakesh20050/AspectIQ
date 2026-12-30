"""PDF utilities for AspectIQ bulk review analysis."""
from __future__ import annotations

import io
import re
from pathlib import Path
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
        if isinstance(uploaded_file, (str, Path)):
            data = Path(uploaded_file).read_bytes()
        elif hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
            data = uploaded_file.read()
        elif hasattr(uploaded_file, "getvalue"):
            data = uploaded_file.getvalue()
        else:
            data = uploaded_file
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError("PDF input must be a file, path, or bytes-like object.")
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text:
                parts.append(text)
        result = "\n\n".join(parts).strip()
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
    cleaned = "\n".join(lines).strip()

    boundary_pattern = re.compile(
        r"(?m)^\s*(?:"
        r"\d+\s*[\).:-]\s+"
        r"|[-*]\s+"
        r"|(?:review|feedback)\s*\d*\s*[:.-]\s*"
        r")",
        re.IGNORECASE,
    )

    chunks = []
    for block in re.split(r"\n\s*\n+", cleaned):
        block = block.strip()
        if not block:
            continue
        boundaries = list(boundary_pattern.finditer(block))
        if boundaries:
            for index, match in enumerate(boundaries):
                start = match.start()
                end = boundaries[index + 1].start() if index + 1 < len(boundaries) else len(block)
                chunk = block[start:end].strip()
                chunk = re.sub(r"^\s*(?:\d+\s*[\).:-]|[-*]|(?:review|feedback)\s*\d*\s*[:.-])\s*", "", chunk, count=1, flags=re.IGNORECASE)
                if chunk:
                    chunks.append(chunk)
        else:
            chunks.append(block)

    if len(chunks) < 2:
        lines = [c.strip() for c in cleaned.split("\n") if c.strip()]
        if len(lines) > 1:
            sentence_endings = sum(
                bool(re.search(r"[.!?][)\]\"']?$", line)) for line in lines
            )
            looks_like_separate_reviews = (
                sentence_endings >= max(2, int(len(lines) * 0.75))
            )
            if looks_like_separate_reviews:
                chunks = lines

    reviews = []
    for chunk in chunks:
        collapsed = re.sub(r"\s+", " ", chunk).strip()
        collapsed = re.sub(r"\s+([,.!?;])", r"\1", collapsed)
        if collapsed:
            reviews.append(collapsed)
    return reviews


if __name__ == "__main__":
    assert len(split_reviews_from_text("A" * 100 + "\n\n" + "B" * 100)) == 2
    assert split_reviews_from_text("") == []
    assert split_reviews_from_text("short\nPage 1 of 2\n") == ["short"]
    print("pdf_utils self-test OK")