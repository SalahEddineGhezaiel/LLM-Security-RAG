"""Streamlit chat UI over the RAG pipeline. Run from the project root:  streamlit run app.py"""
import streamlit as st

from src import config
from src.generate import env_key, source_label
from src.pipeline import ask, min_score

EXAMPLES = ["What is LLM01 prompt injection and how do I mitigate it?",
            "How can attackers poison a RAG knowledge base?",
            "What does NIST mean by confabulation?"]

st.set_page_config(page_title="LLM Security RAG", page_icon="🛡️", layout="wide")  # wide: diagnostics tables need room
st.title("🛡️ LLM Security Assistant")
st.caption("Answers from the OWASP Top 10 for LLM Applications 2026, NIST AI 600-1 and the OWASP Prompt Injection "
           "Cheat Sheet — with page-level sources.")


@st.cache_resource(show_spinner="Loading the models and index (a fresh deploy builds the index first, ~2 min)…")
def warm_up():
    if not (config.INDEX_DIR / "manifest.json").exists():  # fresh deploy: storage/ is not in git
        from src.ingest import main
        main()
    from src.retrieve import retrieve
    retrieve("warm up")


warm_up()
st.session_state.setdefault("history", [])
history = st.session_state.history

with st.sidebar:
    st.subheader("About the corpus")
    st.markdown("\n".join(f"- {title} — pages {first}–{last}" for title, first, last in config.DOCS.values()))
    # a .env key (local run) is used as is; a deploy without one asks each visitor for their own
    api_key = None if env_key() else st.text_input(
        "Your Groq API key", type="password", help="Free at console.groq.com. Used for this session only, never stored.")
    has_key = bool(env_key() or api_key)
    if not has_key:
        st.info("Paste a Groq API key to ask questions.")
    diagnostic = st.toggle("Diagnostic mode")
    if diagnostic:
        st.subheader("Pipeline switches")
        # shortcut: flips process-wide config, fine for a single-user local demo; use per-session settings if deployed for many users
        config.USE_HYBRID = st.toggle("Hybrid search (BM25 + vectors)", value=config.USE_HYBRID, key="use_hybrid")
        config.USE_RERANK = st.toggle("Cross-encoder relevance gate", value=config.USE_RERANK, key="use_rerank")
        config.RERANK_REORDER = st.toggle("Reorder by cross-encoder", value=config.RERANK_REORDER, key="rerank_reorder")
        config.USE_CACHE = st.toggle("Semantic cache", value=config.USE_CACHE, key="use_cache")


@st.cache_data
def raw_and_clean(name):
    from src.ingest import clean_pages, load_pages
    _, first, last = config.DOCS[name]
    raw, _ = load_pages(config.RAW_DIR / name, first, last)
    return raw, clean_pages(raw)  # cleaned per document: header detection needs all its pages


def show_corpus():
    """Ingestion results (steps 1-5), read back from the built index."""
    from collections import Counter

    from src.retrieve import _collection, _corpus
    c = _corpus()
    children = Counter(m["source"] for m in c["metas"])
    parents = Counter((m["source"], m["parent_id"]) for m in c["metas"])
    with st.expander("Corpus & index (ingestion results)"):
        st.markdown("**Documents loaded**")
        st.dataframe([{"file": f, "pages ingested": f"{a}–{b} ({b - a + 1} p.)",
                       "parent chunks": sum(1 for s, _ in parents if s == f), "child chunks": children[f]}
                      for f, (_, a, b) in config.DOCS.items()], hide_index=True)
        cols = st.columns(4)
        cols[0].metric("Vectors indexed", _collection().count())
        cols[1].metric("Dimension", c["emb"].shape[1])
        cols[2].metric("Metric", _collection().metadata.get("hnsw:space", "l2"))
        cols[3].metric("Store", "Chroma")
        st.caption(f"Embedding model: {config.EMBED_MODEL} · child {config.CHILD_CHARS} chars, overlap "
                   f"{config.CHILD_OVERLAP} · parent {config.PARENT_CHARS} chars")
        name = st.selectbox("Document", list(config.DOCS), key="corpus_doc")
        _, first, last = config.DOCS[name]
        page = st.number_input("Page", first, last, first, key="corpus_page")
        raw, clean = raw_and_clean(name)
        left, right = st.columns(2)
        left.markdown("**Raw extracted text**")
        left.text(raw[page - first][:1200])
        right.markdown("**After preprocessing**")
        right.text(clean[page - first][:1200])
        st.markdown("**First child chunks on this page, with their metadata**")
        rows = [{"id": cid, "text": t, **m} for cid, t, m in zip(c["ids"], c["texts"], c["metas"])
                if m["source"] == name and m["page_start"] <= page <= m["page_end"]]
        for col, row in zip(st.columns(2), rows[:2]):
            col.json(row)


def pages(chunk):
    return (f"p.{chunk['page_start']}" if chunk["page_start"] == chunk["page_end"]
            else f"p.{chunk['page_start']}-{chunk['page_end']}")


def show_diagnostics(result):
    t, u = result["timings_ms"], result["usage"]
    with st.expander("Diagnostics"):
        for col, step in zip(st.columns(5), ["rewrite", "cache", "retrieval", "rerank", "generation"]):
            col.metric(step.capitalize(), f"{t[step]} ms")
        for col, key in zip(st.columns(3), ["prompt_tokens", "completion_tokens", "rewrite_tokens"]):
            col.metric(key.replace("_", " ").capitalize(), u[key])
        st.markdown("**Retrieved chunks**")
        if result["cached"]:
            st.caption("Chunks below are from the original answer.")
        sent = set(result["context_ids"])
        # strings, so None shows as empty and a column never mixes numbers with blanks
        blank = lambda v, fmt="{}": "" if v is None else fmt.format(v)
        rows = [{"rank": i, "score": round(c["score"], 2), "vector rank": blank(c["vector_rank"]),
                 "BM25 rank": blank(c["bm25_rank"]), "rerank": blank(c["rerank_score"], "{:.2f}"),
                 "source": c["title"], "pages": pages(c), "section": c["section"],
                 "sent to LLM": "✓" if c["parent_id"] in sent else "", "text": c["text"]}
                for i, c in enumerate(result["chunks"], 1)]
        st.dataframe(rows, hide_index=True,
                     column_config={"text": st.column_config.TextColumn("text", width="large")})


def show_answer(turn):
    if turn["error"]:
        st.error(f"Could not get an answer: {turn['error']}")
        return
    r = turn["result"]
    st.markdown(r["answer"])
    if r["standalone"] != r["question"]:
        st.caption(f"🔎 Searched as: {r['standalone']}")
    if r["cached"]:
        st.caption(f"⚡ From cache — same meaning as “{r['cached']['cached_question']}” "
                   f"(similarity {r['cached']['similarity']:.2f}), {r['saved_tokens']} tokens saved")
    if r["refused"] == "low_score":
        st.info(f"Not covered by the corpus: the best match scored {r['top_score']:.2g}, below the "
                f"{min_score()} threshold, so the LLM was not called.")
    elif r["refused"] == "llm":
        st.info("The model found no answer in the retrieved sources.")
    if r["citations"]["uncited"]:
        st.warning("⚠ Not backed by a source:\n\n" +"\n".join(f"- {s}" for s in r["citations"]["uncited"]))
    if r["citations"]["invalid"]:
        st.warning(f"⚠ Invalid citation numbers: {', '.join(map(str, r['citations']['invalid']))}")
    if r["sources"]:
        st.markdown("**Sources**")
        for s in r["sources"]:
            st.markdown(f"[{s['n']}] {source_label(s)}")  # scores only in Diagnostics: a small probability can be a good source
    if diagnostic:
        show_diagnostics(r)


if diagnostic:
    show_corpus()

for turn in history:
    st.chat_message("user").markdown(turn["question"])
    with st.chat_message("assistant"):
        show_answer(turn)

examples = st.empty()
clicked = None
if not history:
    with examples.container():
        st.caption("Try an example:")
        for q in EXAMPLES:  # stacked, not in columns: full questions stay readable in narrow windows
            if st.button(q, disabled=not has_key):
                clicked = q

question = st.chat_input("Ask about LLM application security…", disabled=not has_key) or clicked
if question:
    examples.empty()
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the corpus…"):
            try:
                past = [{"question": t["question"], "answer": t["result"]["answer"]} for t in history if t["result"]]
                turn = {"question": question, "result": ask(question, history=past, api_key=api_key), "error": None}
            except Exception as e:  # Groq rate limit, network, missing key: show it, don't crash the app
                turn = {"question": question, "result": None, "error": str(e)}
        history.append(turn)
        show_answer(turn)

with st.sidebar:
    # stats come after the new turn so they already count it
    st.subheader("Session stats")
    done = [t["result"] for t in history if t["result"]]
    st.metric("Questions asked", len(history))
    st.metric("LLM calls skipped", sum(r["refused"] == "low_score" for r in done))
    st.metric("Cache hits", sum(bool(r["cached"]) for r in done))
    st.metric("Tokens used", sum(sum(r["usage"].values()) for r in done))
    st.metric("Tokens saved by cache", sum(r["saved_tokens"] for r in done))
    # a callback runs before the next rerun, so the cleared history renders at once
    st.button("Clear conversation", on_click=history.clear)
