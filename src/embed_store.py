"""Stage 2: chunks -> embeddings -> Chroma vector store.

Run:  python -m src.embed_store data/pdfs     (ingest + index every PDF in the folder)
"""
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from .config import CHROMA_DIR, COLLECTION, EMBED_MODEL
from .ingest import ingest_pdf


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    """Text -> vectors. Normalised so cosine similarity = dot product."""
    return get_model().encode(texts, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


BATCH = 1000  # Chroma rejects a single add() larger than ~5461 items; also keeps memory low


def add_chunks(col, chunks: list[dict]) -> None:
    """Embed and store chunks in batches."""
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        texts = [c["text"] for c in batch]
        col.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed(texts),
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)} chunks", flush=True)


def index_pdf(pdf_path, size=None, overlap=None) -> int:
    """(Re)index one PDF. Old chunks from the same file are removed first."""
    kwargs = {k: v for k, v in (("size", size), ("overlap", overlap)) if v is not None}
    chunks = ingest_pdf(pdf_path, **kwargs)
    col = get_collection()
    col.delete(where={"source": Path(pdf_path).name})
    if not chunks:
        return 0
    add_chunks(col, chunks)
    return len(chunks)


def list_sources() -> list[str]:
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    for pdf in sorted(folder.glob("*.pdf")):
        print(f"{pdf.name}: indexed {index_pdf(pdf)} chunks")
