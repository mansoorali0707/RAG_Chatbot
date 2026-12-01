"""Stage 1: PDF -> page text -> chunks (each chunk remembers its source file and page).

Run:  python -m src.ingest data/pdfs          (prints chunks so you can inspect them)
"""
import sys
from pathlib import Path

import pymupdf  # PyMuPDF

from .config import CHUNK_OVERLAP, CHUNK_SIZE

SEPARATORS = ["\n\n", "\n", ". ", " "]  # try the most "natural" boundary first


def extract_pages(pdf_path) -> list[tuple[int, str]]:
    """Return [(page_number starting at 1, text), ...]."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append((i, text))
    return pages


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Recursively break text into pieces no longer than `size`."""
    if len(text) <= size:
        return [text]
    if not seps:  # no separator left: hard cut
        return [text[i:i + size] for i in range(0, len(text), size)]
    out = []
    parts = text.split(seps[0])
    if seps[0] == ". ":  # keep the full stop that split() removed
        parts = [p + "." for p in parts[:-1]] + parts[-1:]
    for part in parts:
        out.extend(_split(part, size, seps[1:]) if len(part) > size else [part])
    return out


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~`size` char chunks; each chunk starts with the tail of the previous one."""
    pieces = [p.strip() for p in _split(text, size, SEPARATORS) if p.strip()]
    chunks, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:  # don't start mid-word
                tail = tail[tail.index(" ") + 1:]
            cur = f"{tail} {piece}".strip()
        else:
            cur = f"{cur} {piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def ingest_pdf(pdf_path, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Chunk page by page so every chunk has an exact page number for citations."""
    source = Path(pdf_path).name
    chunks = []
    for page, text in extract_pages(pdf_path):
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            chunks.append({"id": f"{source}:{page}:{i}", "text": chunk, "source": source, "page": page})
    return chunks


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    pdfs = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
    for pdf in pdfs:
        chunks = ingest_pdf(pdf)
        print(f"\n=== {pdf.name}: {len(chunks)} chunks ===")
        for c in chunks[:5]:
            print(f"--- {c['id']} ({len(c['text'])} chars)\n{c['text']}\n")
