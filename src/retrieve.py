"""Stage 3: question -> embedding -> top-k most similar chunks (no LLM involved).

Run:  python -m src.retrieve "your question"
"""
import sys

from .config import TOP_K
from .embed_store import embed, get_collection


def search(query: str, k: int = TOP_K) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=embed([query]), n_results=k)
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        # Chroma returns cosine distance; similarity = 1 - distance (higher is closer).
        hits.append({"text": text, "source": meta["source"], "page": meta["page"], "score": 1 - dist})
    return hits


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    for n, h in enumerate(search(question), start=1):
        print(f"[{n}] score={h['score']:.3f}  {h['source']} p.{h['page']}\n{h['text']}\n")
