# PDF RAG Chat with Citations

A chatbot that answers questions about your PDFs and shows where each answer came from (file, page and the quoted passage).

The goal of this project is to **learn how Retrieval-Augmented Generation (RAG) works**, so every stage is a small, separate, hand-written Python module that you can run and inspect on its own. It uses no orchestration framework such as LangChain or LlamaIndex, because those hide the steps this project is meant to show.

| Stage | Choice |
|---|---|
| PDF text extraction | [PyMuPDF](https://pymupdf.readthedocs.io/) |
| Chunking | Own recursive splitter, page-aware |
| Embeddings | `all-MiniLM-L6-v2` via `sentence-transformers` (runs locally, free) |
| Vector store | [Chroma](https://www.trychroma.com/) (persistent, on disk) |
| LLM | Anthropic Claude on **Amazon Bedrock** (Converse API) |
| UI | [Streamlit](https://streamlit.io/) |

Tested with Python 3.11 on Windows. The code is cross-platform.

---

## Contents
1. [How RAG works](#1-how-rag-works)
2. [Project layout](#2-project-layout)
3. [Setup](#3-setup)
4. [Configuration](#4-configuration)
5. [Run it stage by stage](#5-run-it-stage-by-stage)
6. [Use the chat UI](#6-use-the-chat-ui)
7. [How citations work](#7-how-citations-work)
8. [Measure and experiment](#8-measure-and-experiment)
9. [Design decisions](#9-design-decisions)
10. [Limitations](#10-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [Security and licensing notes](#12-security-and-licensing-notes)
13. [Ideas for next steps](#13-ideas-for-next-steps)

---

## 1. How RAG works

An LLM only knows what it was trained on. It does not know the contents of your PDFs, and if you ask about them it may invent an answer. RAG fixes this in two phases: **find** the relevant passages first, then ask the model to answer **using only those passages**.

```mermaid
flowchart LR
    subgraph Ingest["INGEST (once per PDF)"]
        A[PDF] --> B[Extract text per page]
        B --> C[Split into chunks<br/>keep file + page]
        C --> D[Embed each chunk<br/>text to vector]
        D --> E[(Chroma<br/>vector store)]
    end
    subgraph Query["QUERY (every question)"]
        Q[Question] --> F[Embed question]
        F --> G[Find top-k most<br/>similar chunks]
        E --> G
        G --> H[Build prompt:<br/>numbered sources + question]
        H --> I[Bedrock Claude<br/>answers with citations]
        I --> J[Answer with [n] markers<br/>mapped to file + page]
    end
```

The key ideas, in the order you meet them:

1. **Extraction.** Text is pulled out of each page. Quality here limits everything after it. Garbled or missing text cannot be retrieved.
2. **Chunking.** Pages are cut into passages of about 800 characters. A chunk must be small enough to be specific and large enough to make sense on its own. Neighbouring chunks overlap by 100 characters so an idea split at a boundary is not lost.
3. **Embeddings.** A small neural network turns each chunk into a list of 384 numbers. Chunks with similar *meaning* get similar numbers, even with different words. That is why "how do I avoid losing messages?" can find a passage about `acks=all`.
4. **Vector search.** The question is embedded the same way, and the store returns the chunks whose vectors are closest (cosine similarity).
5. **Grounded generation.** The retrieved chunks are placed in the prompt as numbered sources. The model is told to answer only from them, cite with `[n]`, and say "I don't know" when the sources do not contain the answer.
6. **Citation mapping.** The `[n]` markers in the answer are mapped back to the stored file name and page, and the quoted passage is shown.

---

## 2. Project layout

```
rag-pdf-chat/
├── src/
│   ├── config.py        Settings (chunk size, k, model IDs). Loads .env.
│   ├── ingest.py        Stage 1: PDF -> pages -> chunks with file + page metadata
│   ├── embed_store.py   Stage 2: chunks -> embeddings -> Chroma. Batched writes.
│   ├── retrieve.py      Stage 3: question -> top-k chunks with similarity scores
│   ├── generate.py      Stage 4: prompt + Bedrock call + citation parsing/validation
│   ├── app.py           Stage 5: Streamlit chat UI with sources and debug view
│   ├── experiments.py   Stage 6: compare chunk sizes and k on your own questions
│   └── check_aws.py     Diagnoses AWS credential and Bedrock model problems
├── data/
│   ├── pdfs/            Your PDFs go here (git-ignored)
│   └── eval_questions.json   Questions + expected page/keyword for experiments
├── make_sample_pdf.py   Creates a 3-page test PDF with known facts
├── .env.example         Template for credentials and settings
├── requirements.txt
└── README.md
```

Each stage imports only the stages before it, so you can run and test any of them alone.

---

## 3. Setup

### Prerequisites
- Python 3.11 or newer
- An AWS account with **Amazon Bedrock model access enabled** for a Claude model in your region (Bedrock console, then Model access)
- About 2 GB of disk. PyTorch is a large dependency.

### Install

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The commands call the venv's Python directly, so you do not need to activate it. To activate it instead:
- Windows: `.\.venv\Scripts\Activate.ps1` (note the leading `.\`). If PowerShell blocks it, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- macOS / Linux: `source .venv/bin/activate`

The first run downloads the embedding model (about 90 MB) from Hugging Face and caches it.

### AWS credentials

Credentials are read from **environment variables**. Use either option:

**Option A: `.env` file (recommended).** Copy the template and fill it in:
```powershell
Copy-Item .env.example .env        # macOS/Linux: cp .env.example .env
```
```ini
AWS_ACCESS_KEY_ID=ASIA...
AWS_SECRET_ACCESS_KEY=...
AWS_SESSION_TOKEN=...              # only for temporary credentials (SSO, assumed role)
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=us.anthropic.claude-haiku-4-5-20251001-v1:0
```
Write values without quotes or spaces. `.env` is git-ignored.

**Option B: shell variables** for the current session:
```powershell
$env:AWS_ACCESS_KEY_ID = "..."
$env:AWS_SECRET_ACCESS_KEY = "..."
$env:AWS_SESSION_TOKEN = "..."
```

If a variable is set in both places, the **shell value wins**. Alternatively, use a Bedrock API key by setting `AWS_BEARER_TOKEN_BEDROCK` instead of the three values above.

Verify everything with the checker. It never prints secret values:
```powershell
.\.venv\Scripts\python.exe -m src.check_aws
```
It reports which variables are set and where they came from, runs an identity check, sends a one-word test prompt to your model, and on failure lists the Claude inference profiles your account can use.

---

## 4. Configuration

All settings live in `src/config.py` and can be overridden with environment variables or `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` | `800` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `100` | Characters repeated between neighbouring chunks |
| `TOP_K` | `5` | Chunks retrieved per question |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Any `sentence-transformers` model. Changing it requires re-indexing |
| `CHROMA_DIR` | `chroma_db` | Where the vector store is saved |
| `AWS_REGION` | `us-east-1` | Bedrock region |
| `BEDROCK_MODEL_ID` | Claude Haiku 4.5 profile | Must be a model or inference profile enabled for your account |

**Changing `CHUNK_SIZE` or `CHUNK_OVERLAP` only affects documents indexed afterwards.** Re-run the indexing stage to rebuild.

---

## 5. Run it stage by stage

Put PDFs in `data/pdfs/`. To try the project without your own documents, create the sample PDF:
```powershell
.\.venv\Scripts\python.exe make_sample_pdf.py
```
It writes a 3-page fake product manual with known facts, so you can check answers by eye.

Then run the stages in order. Each prints something you can inspect.

### Stage 1: extract and chunk
```powershell
.\.venv\Scripts\python.exe -m src.ingest data/pdfs
```
Prints the number of chunks per PDF and the first few chunks with their IDs (`file:page:index`) and lengths. **Read them.** Look for broken words, repeated headers and footers, and sentences cut in half.

Chunks are built **page by page**, so a chunk never spans two pages. This guarantees an exact page number for every citation, at the cost of splitting an idea that crosses a page break.

### Stage 2: embed and store
```powershell
.\.venv\Scripts\python.exe -m src.embed_store data/pdfs
```
Embeds every chunk and saves it, with its file and page, into `chroma_db/`. Re-running replaces the old chunks of the same file, so indexing is safe to repeat. Large books are processed in batches of 1,000 with a progress line.

### Stage 3: retrieve (no LLM, no AWS)
```powershell
.\.venv\Scripts\python.exe -m src.retrieve "How long does the battery last?"
```
Prints the top-k chunks with similarity scores. This is the most useful stage for learning: when answers are bad, check here first. If the right chunk is not in this list, no prompt can fix it.

Scores are cosine similarity (1 is identical direction). For this small model, a correct match for a short question often scores only 0.3 to 0.6. What matters is the **ranking**, not the absolute number.

### Stage 4: generate a cited answer
```powershell
.\.venv\Scripts\python.exe -m src.generate "How long does charging take and what cable is used?"
```
Expected output (the wording varies):
```
Charging takes 2 hours using a USB-C cable that is included in the box [1].

[1] sample_manual.pdf p.2 (score 0.400)
```
Here `[1]` is the position of the source in this answer's prompt, not a page number. The page comes from the stored metadata.

---

## 6. Use the chat UI

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```
Opens at http://localhost:8501.

**Sidebar**
- **Upload PDFs**, then **Index uploaded PDFs**. The original file name is kept, because citations show it.
- **Chunk size / overlap** for the uploads you index next.
- **Chunks retrieved (k)** slider. Higher k gives the model more context but more noise and cost.
- **Show retrieval debug view** toggle.

**Chat**
- Each answer lists the sources it cited. Expand one to read the exact passage, with file name and page.
- A warning appears if the model cites a source number that does not exist.
- The debug panel shows every retrieved chunk with its score, whether it was cited, and the full prompt sent to the model.

**Things to try**

| Question | Expected |
|---|---|
| A fact stated in your PDF | Correct answer with `[n]` citations that point to the right page |
| A paraphrase using different words than the text | Still finds the passage (semantic search) |
| Something not in the documents ("What is the capital of France?") | "I don't know based on the provided documents." |

Chat history is kept for display only. **Each question is answered independently**, so a follow-up like "what is its default?" does not know what "its" refers to (see [Limitations](#10-limitations)).

---

## 7. How citations work

1. **Store.** Every chunk is saved with `{source: file name, page: PDF page number}`.
2. **Prompt.** The retrieved chunks are numbered and labelled:
   ```
   Sources:
   [1] (sample_manual.pdf, p.2): Installation ... Charging takes 2 hours using the USB-C cable ...
   [2] (sample_manual.pdf, p.1): ...

   Question: How long does charging take?
   ```
3. **Instruction.** The system prompt requires the model to cite every claim as `[n]`, use only numbers from the list, answer "I don't know based on the provided documents." when the sources lack the answer, never use outside knowledge, and treat the sources as data rather than instructions. Temperature is 0 for repeatable answers.
4. **Parse and validate.** After generation, a regex extracts every `[n]` from the answer. Numbers within the retrieved set are mapped back to file and page. Numbers outside the set are reported as **invalid citations** (the model made them up), and the UI warns you.

Limits to know about:
- **Valid does not mean correct.** The check proves that source `[2]` exists, not that it supports the sentence it follows. Always spot-check by reading the quoted passage.
- **Page numbers are PDF page indexes** (the first page is 1). A book's printed page numbers usually differ because of the cover and front matter. A constant offset is normal.

---

## 8. Measure and experiment

Judging by feel does not scale. `src.experiments` rebuilds an **in-memory** index at several chunk sizes (your real index is untouched) and scores retrieval on questions you provide.

### Add questions
Edit `data/eval_questions.json`. Each entry needs the question, the PDF file name, the PDF page where the answer is, and a keyword that must appear in the retrieved text:
```json
{"question": "What does the acks producer setting control?",
 "source": "my-book.pdf", "page": 123, "keyword": "acks"}
```
Verify the page by opening the PDF. Use 10 to 15 questions for stable numbers. Questions whose `source` is not in `data/pdfs/` are skipped.

### Run
```powershell
.\.venv\Scripts\python.exe -m src.experiments --sizes 400 800 1600 --k 3 5
```
Options: `--sizes`, `--k`, `--overlap`, `--pdfs`, `--questions`.

| Column | Meaning |
|---|---|
| `chunks` | How many chunks that chunk size produced |
| `page hit` | The expected page was among the top k |
| `answer hit` | A retrieved chunk contains the keyword. This is what the LLM needs |
| `top1 score` | Mean similarity of the best chunk |

Each size re-embeds every PDF on CPU, so small sizes on a large book take several minutes. A 3-page PDF scores about the same at every size. Differences appear on real documents.

### Questions to explore
- Do smaller chunks raise the score but lose the context needed to answer?
- Does raising k improve "answer hit"? Does the final answer get worse from extra irrelevant sources?
- Does the model say "I don't know" when the PDFs lack the answer, or does it invent one?

---

## 9. Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| No LangChain / LlamaIndex | Frameworks hide chunking, retrieval and prompt assembly, which are the things this project teaches | You write a few hundred lines yourself |
| Local embeddings | Free, offline after the first download, nothing leaves your machine | Weaker than large hosted embedding models |
| Chunking per page | Exact page for every citation | An idea crossing a page break is split |
| Recursive splitter (paragraph, line, sentence, word) | Prefers natural boundaries over cutting mid-sentence | Simple rules, not layout-aware |
| Chroma, persistent | Zero setup, stores metadata, survives restarts | Single machine, not for many users |
| Cosine similarity, normalised vectors | Standard for text embeddings | Scores are not percentages |
| Bedrock Converse API | One API shape across Claude versions | Model IDs change. Old ones are retired, so check `check_aws` |
| Temperature 0 | Repeatable answers for testing | Less varied phrasing |

---

## 10. Limitations

- **Text-based PDFs only.** Scanned pages produce no text. Indexing prints 0 chunks. OCR is not included.
- **Tables, figures and multi-column layouts** extract poorly or in the wrong reading order.
- **No conversation memory.** Follow-up questions are not rewritten into standalone questions.
- **Pure semantic search.** Exact identifiers such as configuration names can rank lower than expected. Hybrid keyword search would help.
- **No re-ranking.** Results are ordered by embedding similarity only.
- **No relevance cut-off.** The model is called even when nothing relevant was retrieved, and relies on the prompt to refuse.
- **English-oriented embedding model.**
- **Single user, local store.** No authentication.

---

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `.venv\Scripts\Activate.ps1 : The module '.venv' could not be loaded` | PowerShell needs the `.\` prefix: `.\.venv\Scripts\Activate.ps1` |
| `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call `.\.venv\Scripts\python.exe` directly |
| `ModuleNotFoundError: No module named 'chromadb'` | Your system Python ran, not the venv. Prompt should start with `(.venv)`, or use `.\.venv\Scripts\python.exe` |
| `UnrecognizedClientException: security token ... invalid` | Credentials are expired or mixed from different sessions. Replace key, secret and session token together. Run `src.check_aws` to see conflicts between shell and `.env` |
| `ResourceNotFoundException: ... reached the end of its life` | The model was retired. Set `BEDROCK_MODEL_ID` to a current one. `src.check_aws` lists what your account can use |
| `AccessDeniedException` on a model | Enable that model in the Bedrock console (Model access) for your region |
| `ValidationException: on-demand throughput isn't supported` | Use an inference profile ID with a region prefix (for example `us.anthropic...`), not the bare model ID |
| `Batch size of N is greater than max batch size of 5461` | Fixed in this version: writes are batched. Update to the latest code |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Harmless. It is the embedding-model check. Set `HF_HUB_OFFLINE=1` after the first download to skip it, or set a free `HF_TOKEN` |
| Indexing prints `0 chunks` | The PDF is scanned images with no text layer. Needs OCR |
| Answer cites the wrong page | Check the debug view. The page is PDF index, not printed page number. If the cited text really does not support the claim, try a smaller chunk size or a lower k |
| Right chunk never retrieved | Run `src.retrieve` for the question. Try a different chunk size, then see the ideas in section 13 |
| Changed `CHUNK_SIZE`, nothing changed | Chunking happens at indexing time. Re-run `src.embed_store` |

---

## 12. Security and licensing notes

- **Never commit `.env` or credentials.** `.env` is git-ignored. If you ever commit a key by mistake, revoke it immediately. Deleting it from a later commit does not remove it from history.
- Prefer **temporary credentials** (SSO or assumed role) over long-lived access keys.
- **Do not commit PDFs.** `data/pdfs/` is git-ignored because documents may be private or copyrighted. Share download links in your own notes instead.
- Retrieved text and your question are **sent to Amazon Bedrock** to generate the answer. Do not index documents your organisation does not allow to be processed there. Embedding runs locally.
- Text inside a PDF is untrusted input to the model. A PDF could contain instructions aimed at the LLM. The system prompt tells the model to treat sources as data and ignore instructions inside them, but this reduces the risk and does not remove it.

---

## 13. Ideas for next steps

Roughly in order of how much each teaches:

1. **Follow-up questions.** Rewrite each question into a standalone one using the chat history before searching.
2. **Hybrid search.** Combine BM25 keyword search with vector search for exact identifiers.
3. **Re-ranking.** Retrieve about 20 chunks, re-score them with a cross-encoder, keep the best 5.
4. **Relevance threshold.** Answer "I don't know" without calling the LLM when the best score is too low.
5. **Streaming answers** in the UI.
6. **Faithfulness check.** Ask a model whether each answer is supported by its cited chunks.
7. **Heading-aware chunks.** Attach the chapter or section title to each chunk.
8. **OCR** for scanned PDFs.
