# LLM Security RAG

**Live demo: [llm-security-rag.streamlit.app](https://llm-security-rag.streamlit.app)** (bring your own free [Groq API key](https://console.groq.com); the app may take a minute to wake up)

A question-answering assistant for developers building LLM applications. It answers from the **OWASP Top 10 for LLM Applications 2026**, **NIST AI 600-1 (Generative AI Profile)** and the **OWASP Prompt Injection Prevention Cheat Sheet**. Every answer cites its page, and the assistant refuses questions that the corpus does not cover.

It is built in plain Python (no LangChain chains), so each pipeline step can be read on its own. Every design choice was **measured** on a hand-written evaluation set, and choices that did not help were dropped.

| Metric (final configuration, [eval/results.md](eval/results.md)) | Value |
|---|---|
| Right page among the 4 sources sent to the LLM (hit@4) | **96%** (vector-only baseline: 88%) |
| Questions that ask about a risk by its ID, e.g. "What does LLM07 cover?" | **75%** (baseline: 50%) |
| Refusal accuracy (answer on-topic questions, refuse off-topic ones) | **100%** (cosine threshold: 94%) |
| Answered questions that cite the expected page | **92%** |
| Repeated question served from the semantic cache | **~1 s and 0 tokens**, vs ~9 s on a miss |

## How it works

```mermaid
flowchart LR
    subgraph Offline["Ingestion (python -m src.ingest)"]
        P[3 PDFs, 76 pages] --> C[Clean: drop headers/footers, fix ligatures]
        C --> S["Chunk: 2000-char parents,<br/>400-char children"]
        S --> E[Embed children<br/>bge-small-en-v1.5]
        E --> V[(Chroma)]
        S --> J[(parents.json)]
    end
    subgraph Online["Question (app.py / src.pipeline)"]
        Q[Question + chat history] --> R[Rewrite follow-up<br/>as standalone]
        R --> K{Semantic cache}
        K -- hit --> A
        K -- miss --> H["Hybrid search:<br/>vectors + BM25, fused with RRF"]
        H --> B[Small-to-big:<br/>children to parents]
        B --> G{Cross-encoder<br/>relevance gate}
        G -- too weak --> X[Refuse, no LLM call]
        G -- ok --> L[Numbered-source prompt<br/>gpt-oss-120b on Groq]
        L --> T[Citation check]
        T --> A[Answer + cited pages]
    end
    V -.-> H
    J -.-> B
```

The 8 mandatory pipeline steps, and where each one lives:

| Step | Implementation |
|---|---|
| 1. Loading | [src/ingest.py](src/ingest.py) `load_pages`: PyMuPDF, only the page ranges listed in [src/config.py](src/config.py) |
| 2. Parsing & preprocessing | `clean_pages`: NFKC normalization; headers and footers detected automatically (lines repeated on at least half the pages); line-wrap joining |
| 3. Chunking & metadata | `chunk_document`: parent/child chunks. Every chunk keeps its source, exact page range and section (taken from the PDF outline) |
| 4. Embeddings | `BAAI/bge-small-en-v1.5`, normalized, with a query-only instruction prefix |
| 5. Indexing & storage | Persistent Chroma collection (cosine), JSON parent store, manifest with a corpus version hash |
| 6. Retrieval | [src/retrieve.py](src/retrieve.py): vector search + BM25, fused with Reciprocal Rank Fusion, then mapped to parents |
| 7. Context augmentation | [src/generate.py](src/generate.py) `build_messages`: numbered sources `[1]…[4]`, each labelled with title, page and section |
| 8. Answer generation | Groq `openai/gpt-oss-120b`; [src/pipeline.py](src/pipeline.py) `ask()` returns the answer, cited sources, retrieved chunks, tokens and per-stage timings |

## Engineering choices, and the evidence behind them

**Small-to-big retrieval.** Small 400-character children are embedded and searched, because they match precisely. Each child points to its 2,000-character parent, and the parent is what the LLM reads, because it has enough context. When several children hit the same parent, that parent is sent once.

**Hybrid search with section headers.** Embeddings capture meaning but miss exact identifiers. In a security corpus, people often ask about "LLM06" or "2.2". BM25 catches these identifiers, and Reciprocal Rank Fusion merges the two rankings. A chunk rarely repeats its own title, so BM25 also indexes each chunk's section title (a contextual header). *Evidence:* hit@4 went from 88% to 96%, and identifier questions from 50% to 75%.

**The cross-encoder judges, it does not sort.** A reranker usually reorders the candidates. On this corpus, reordering **hurt**: hit@4 dropped from 96% to 92%, because the MS MARCO model treats "LLM06" as just another word. Its relevance score, however, separates answerable from unanswerable questions perfectly. Answerable questions have a logit ≥ −3.5 and unanswerable ones ≤ −8.3, while cosine similarity overlaps (0.60 vs 0.66). So hybrid search ranks the candidates, and the cross-encoder decides **whether to answer at all**. Reordering remains available as a switch (`RERANK_REORDER`).

**Refusal before the LLM.** When the best evidence is too weak, the code refuses and never calls the LLM. That costs 0 tokens, and it is predictable, unlike asking a model to "say you don't know".

**Enforced citations.** Sources are numbered in the prompt. After generation, the code converts `【1】` and `[1, 2]` to a common form, keeps **only the sources actually cited**, flags paragraphs without a citation, and flags citations to sources that do not exist. The UI shows these as "Not backed by a source".

**Semantic cache with two guards.** Questions are compared by embedding similarity (≥ 0.95). The cache has two guards. First, "What is LLM01?" and "What is LLM02?" embed almost identically, so a hit also requires **the same identifiers** in both questions. Second, every entry is tied to the **corpus version hash**, so changing a document invalidates old answers. Refusals are never cached. *Evidence:* a hit answers in ~1 s instead of ~9 s, at 0 tokens. *Honest finding:* paraphrases score 0.83–0.92, the same range as different questions (0.86–0.93). With this embedding model, the cache works as a near-duplicate cache rather than a paraphrase cache.

**Query rewriting.** With chat history, a follow-up such as "how do I mitigate it?" is rewritten into a standalone question by the smaller `gpt-oss-20b`, before retrieval and before the cache lookup.

**Cheaper reasoning.** gpt-oss is a reasoning model. `reasoning_effort="low"` roughly halved completion tokens (918 → 482 on a test question) with no visible loss in answer quality.

**Evaluation that is not biased toward the system.** [eval/golden.json](eval/golden.json) was written **from the documents, not from retrieval output**. It contains 26 answerable questions with expected pages, 8 unanswerable ones (4 off-topic, 4 near-domain traps such as Kubernetes RBAC or password hashing, each checked as absent from the corpus), 5 follow-ups and 18 cache pairs. [eval/run_eval.py](eval/run_eval.py) produces the ablation table, the threshold analysis and an end-to-end run.

### Ablation (26 answerable / 8 unanswerable questions)

| Configuration | hit@1 | hit@4 | MRR | hit@4 on IDs | Refusal accuracy | Latency |
|---|---|---|---|---|---|---|
| Vector only | 62% | 88% | 0.734 | 50% | 94% | 39 ms |
| + Hybrid (BM25 + RRF) | 73% | 96% | 0.821 | 75% | 94% | 47 ms |
| **+ Cross-encoder gate (final)** | **73%** | **96%** | **0.821** | **75%** | **100%** | 956 ms |
| + Reorder by cross-encoder | 73% | 92% | 0.804 | 75% | 100% | 823 ms |
| Vector + reorder by cross-encoder | 69% | 85% | 0.753 | 25% | 100% | 458 ms |

### Limits, stated plainly

- The evaluation set is small: one question is worth ~4 points. The refusal threshold was chosen on the same questions it is scored on, so the 100% is optimistic. A held-out set would give an unbiased figure.
- The cross-encoder gate adds ~0.9 s on CPU. Generation latency (~9 s on average) includes rate limiting on Groq's free tier.
- The cheat sheet itself contains "What is the capital of France?" as a test input, so that exact question gets through the gate.
- The pipeline switches in the UI change a process-wide setting. That is fine for a local single-user demo; a multi-user deployment would need per-session settings.

## Run it

Requires Python 3.13 (tested on Windows 11) and a free [Groq API key](https://console.groq.com). The first install downloads PyTorch and the models, which takes a few minutes.

```powershell
git clone https://github.com/SalahEddineGhezaiel/LLM-Security-RAG.git
cd LLM-Security-RAG
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env        # then put your key in .env: GROQ_API_KEY=...
.venv\Scripts\python -m src.ingest
.venv\Scripts\python -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` and `cp` instead.

| Command | What it does |
|---|---|
| `python -m src.ingest` | Builds the index in `storage/index` (run it once, and again after changing documents or chunking) |
| `python -m streamlit run app.py` | Chat UI. Turn on **Diagnostic mode** in the sidebar to see the ingestion results (documents, vector count, raw vs cleaned text, chunks with metadata), retrieved chunks, scores, per-stage timings, tokens and the pipeline switches |
| `python -m src.pipeline "your question"` | The same pipeline from the terminal |
| `python -m pytest -q` | Unit tests (no network, no model download) |
| `python -m eval.run_eval --no-llm` | Retrieval ablation and cache study, with no API calls |
| `python -m eval.run_eval` | Full evaluation, including LLM answers (~60k Groq tokens) |

## Using the interface

- **Chat:** type a question, or click one of the example questions shown on an empty chat. Follow-ups such as "how do I mitigate it?" work: the app shows "Searched as: …" with the rewritten question.
- **Each answer** lists its cited sources (document, page, section). A blue box means the question is not covered by the documents. A yellow warning marks sentences without a citation. "From cache" means the answer was reused, and shows the tokens saved.
- **Sidebar:** the documents and page ranges, session stats (questions, LLM calls skipped, cache hits, tokens used and saved) and a **Clear conversation** button.
- **Diagnostic mode** (sidebar toggle) adds:
  - a **Corpus & index** panel: documents, vector count and dimension, raw vs cleaned text for any page, and sample chunks with their metadata;
  - a **Diagnostics** panel under each answer: time per step, tokens, and the retrieved chunks with their scores and which ones were sent to the LLM;
  - four **pipeline switches**, to compare configurations live:

| Switch | Default | Effect when changed |
|---|---|---|
| Hybrid search (BM25 + vectors) | On | Off: vector search only, weaker on IDs such as "LLM06" |
| Cross-encoder relevance gate | On | Off: a cosine-similarity threshold decides when to refuse |
| Reorder by cross-encoder | Off | On: the cross-encoder also sorts the results (measured worse) |
| Semantic cache | On | Off: every question is answered fresh |

## Project layout

```
app.py                Streamlit UI (chat, sources, diagnostics, switches)
src/config.py         every setting and threshold, with the reason for its value
src/ingest.py         steps 1-5
src/retrieve.py       step 6: hybrid search, RRF, cross-encoder, small-to-big
src/generate.py       steps 7-8, query rewriting, citation check
src/cache.py          semantic cache
src/pipeline.py       ask(): rewrite -> cache -> retrieve -> gate -> generate
eval/                 golden set, evaluation runner, results
tests/                unit tests
data/raw/             corpus PDFs and SOURCES.md (links, licenses, page ranges)
```

## Stack

| Layer | Choice | Why |
|---|---|---|
| Parsing | PyMuPDF | Fast, gives exact page numbers and the PDF outline (used for section labels) |
| Chunking | langchain-text-splitters | Good recursive splitter. It is the only LangChain package used |
| Embeddings | sentence-transformers, bge-small-en-v1.5 | English corpus, runs on CPU, strong for its size |
| Keyword search | rank-bm25 | Exact identifier matching for hybrid search |
| Relevance gate | cross-encoder ms-marco-MiniLM-L-6-v2 | Reads the question and the chunk together, which gives a reliable relevance score |
| Vector store | Chroma (persistent) | No server; supports metadata filters (used by the cache) |
| LLM | Groq: gpt-oss-120b (answers), gpt-oss-20b (rewriting) | Fast, free tier, OpenAI-compatible API |
| UI | Streamlit | Built-in chat components; session state holds the history |

## Corpus and licenses

The 3 documents are public and redistributed unmodified: OWASP documents under CC BY-SA 4.0, and NIST AI 600-1 as a U.S. Government work. The pipeline ingests 76 pages. Appendix mapping tables are left out because they repeat risk IDs without explaining them, which adds retrieval noise. Links, licenses and page ranges are in [data/raw/SOURCES.md](data/raw/SOURCES.md).
