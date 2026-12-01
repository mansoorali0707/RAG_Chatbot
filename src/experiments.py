"""Stage 6: compare chunk sizes and k on your own questions. No LLM, no AWS.

Run:  python -m src.experiments
      python -m src.experiments --sizes 200 400 800 1600 --overlap 100 --k 1 3 5

Questions come from data/eval_questions.json. Each has the question, the expected
source file and page, and a keyword that should appear in the retrieved text.
Add questions about your own PDFs to measure them.

Metrics (per chunk size, per k):
  page hit   - an expected-page chunk is among the top k
  answer hit - a retrieved chunk contains the keyword (what the LLM would need)
  top1 score - mean similarity of the best chunk (higher = closer match)
Uses an in-memory Chroma store, so your real index is untouched.
"""
import argparse
import json
from pathlib import Path

import chromadb

from .embed_store import add_chunks, embed
from .ingest import ingest_pdf


def build_index(pdfs, size, overlap):
    col = chromadb.EphemeralClient().create_collection(
        f"exp_{size}_{overlap}", metadata={"hnsw:space": "cosine"}
    )
    n = 0
    for pdf in pdfs:
        chunks = ingest_pdf(pdf, size=size, overlap=overlap)
        if not chunks:
            continue
        add_chunks(col, chunks)
        n += len(chunks)
    return col, n


def evaluate(col, questions, k):
    page_hits = answer_hits = 0
    top1 = 0.0
    for q in questions:
        res = col.query(query_embeddings=embed([q["question"]]), n_results=min(k, col.count()))
        metas, docs, dists = res["metadatas"][0], res["documents"][0], res["distances"][0]
        top1 += 1 - dists[0]
        page_hits += any(m["source"] == q["source"] and m["page"] == q["page"] for m in metas)
        answer_hits += any(q["keyword"].lower() in d.lower() for d in docs)
    n = len(questions)
    return page_hits / n, answer_hits / n, top1 / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdfs", default="data/pdfs")
    p.add_argument("--questions", default="data/eval_questions.json")
    p.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1600])
    p.add_argument("--overlap", type=int, default=100)
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    args = p.parse_args()

    pdfs = sorted(Path(args.pdfs).glob("*.pdf"))
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    names = {p.name for p in pdfs}
    questions = [q for q in questions if q["source"] in names]
    if not pdfs or not questions:
        raise SystemExit("Need PDFs in --pdfs and questions whose 'source' matches a PDF name.")

    print(f"{len(pdfs)} PDF(s), {len(questions)} question(s), overlap={args.overlap}\n")
    print(f"{'chunk size':>10} {'chunks':>6} {'k':>3} {'page hit':>9} {'answer hit':>11} {'top1 score':>11}")
    for size in args.sizes:
        overlap = min(args.overlap, size // 2)
        col, n = build_index(pdfs, size, overlap)
        for k in args.k:
            page, ans, top1 = evaluate(col, questions, k)
            print(f"{size:>10} {n:>6} {k:>3} {page:>9.0%} {ans:>11.0%} {top1:>11.3f}")


if __name__ == "__main__":
    main()
