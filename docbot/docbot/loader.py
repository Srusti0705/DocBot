"""Step 1: read a document page by page, so every answer can cite a page number."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    number: int      # 1-based
    text: str


def load_pages(path: str) -> list[Page]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if p.suffix.lower() == ".pdf":
        raw = [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(str(p)).pages, start=1)]
    else:
        raw = [(1, p.read_text(encoding="utf-8"))]
    pages = [Page(n, t) for n, t in raw if t.strip()]
    if not pages:
        raise ValueError("no text could be extracted (scanned PDFs need OCR first)")
    return pages
