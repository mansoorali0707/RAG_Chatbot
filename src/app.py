"""Stage 5: Streamlit chat UI with citations and a retrieval debug view.

Run:  streamlit run src/app.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src.*` imports work

import streamlit as st

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K
from src.embed_store import index_pdf, list_sources
from src.generate import answer

st.set_page_config(page_title="PDF RAG Chat", layout="wide")
st.title("PDF RAG Chat with citations")

with st.sidebar:
    st.header("Documents")
    size = st.number_input("Chunk size (chars)", 200, 4000, CHUNK_SIZE, step=100)
    overlap = st.number_input("Chunk overlap", 0, 500, CHUNK_OVERLAP, step=25)
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if files and st.button("Index uploaded PDFs"):
        for f in files:
            # Keep the original file name: it is what citations display.
            path = Path(tempfile.mkdtemp()) / f.name
            path.write_bytes(f.getvalue())
            with st.spinner(f"Indexing {f.name}..."):
                n = index_pdf(path, size=int(size), overlap=int(overlap))
            st.success(f"{f.name}: {n} chunks")
    st.caption("Indexed: " + (", ".join(list_sources()) or "nothing yet"))
    k = st.slider("Chunks retrieved (k)", 1, 15, TOP_K)
    debug = st.checkbox("Show retrieval debug view", value=True)


def show_sources(msg):
    for n in msg["cited"]:
        h = msg["hits"][n - 1]
        with st.expander(f"[{n}] {h['source']}, page {h['page']}"):
            st.write(h["text"])
    if msg["invalid"]:
        st.warning(f"Model cited non-existent sources: {msg['invalid']}")
    if debug and msg["hits"]:
        with st.expander("Debug: all retrieved chunks and prompt"):
            for n, h in enumerate(msg["hits"], start=1):
                mark = "cited" if n in msg["cited"] else "not cited"
                st.markdown(f"**[{n}]** score `{h['score']:.3f}` ({mark}) - {h['source']} p.{h['page']}")
                st.text(h["text"])
            st.code(msg["prompt"], language="text")


if "history" not in st.session_state:
    st.session_state.history = []

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m)

if question := st.chat_input("Ask about your PDFs"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                r = answer(question, k)
            except Exception as e:  # e.g. missing AWS credentials or model access
                r = {"answer": f"Error: {e}", "hits": [], "cited": [], "invalid": [], "prompt": ""}
        st.markdown(r["answer"])
        msg = {"role": "assistant", "content": r["answer"], **{x: r[x] for x in ("hits", "cited", "invalid", "prompt")}}
        show_sources(msg)
    st.session_state.history.append(msg)
