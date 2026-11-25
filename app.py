"""Streamlit chat UI over the RAG pipeline. Run from the project root:  streamlit run app.py"""
import streamlit as st

from src import config
from src.generate import source_label
from src.pipeline import ask

EXAMPLES = ["What is LLM01 prompt injection and how do I mitigate it?",
            "How can attackers poison a RAG knowledge base?",
            "What does NIST mean by confabulation?"]

st.set_page_config(page_title="LLM Security RAG", page_icon="🛡️")
st.title("🛡️ LLM Security Assistant")
st.caption("Answers from the OWASP Top 10 for LLM Applications 2026, NIST AI 600-1 and the OWASP Prompt Injection "
           "Cheat Sheet — with page-level sources.")


@st.cache_resource(show_spinner="Loading the embedding model and index…")
def warm_up():
    from src.retrieve import retrieve
    retrieve("warm up")


warm_up()
st.session_state.setdefault("history", [])
history = st.session_state.history

with st.sidebar:
    st.subheader("About the corpus")
    st.markdown("\n".join(f"- {title} — pages {first}–{last}" for title, first, last in config.DOCS.values()))
    diagnostic = st.toggle("Diagnostic mode")


def pages(chunk):
    return (f"p.{chunk['page_start']}" if chunk["page_start"] == chunk["page_end"]
            else f"p.{chunk['page_start']}-{chunk['page_end']}")


def show_diagnostics(result):
    t, u = result["timings_ms"], result["usage"]
    with st.expander("Diagnostics"):
        for col, label, value in zip(st.columns(4), ["Retrieval", "Generation", "Prompt tokens", "Completion tokens"],
                                     [f"{t['retrieval']} ms", f"{t['generation']} ms",
                                      u["prompt_tokens"], u["completion_tokens"]]):
            col.metric(label, value)
        st.markdown("**Retrieved chunks**")
        sent = set(result["context_ids"])
        rows = [{"rank": i, "score": round(c["score"], 2), "source": c["title"], "pages": pages(c),
                 "section": c["section"], "parent_id": c["parent_id"],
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
    if r["refused"] == "low_score":
        top = r["chunks"][0]["score"] if r["chunks"] else 0
        st.info(f"Not covered by the corpus: the best match scored {top:.2f}, below the "
                f"{config.MIN_RETRIEVAL_SCORE} threshold, so the LLM was not called.")
    elif r["refused"] == "llm":
        st.info("The model found no answer in the retrieved sources.")
    if r["citations"]["uncited"]:
        st.warning("⚠ Not backed by a source:\n\n" +"\n".join(f"- {s}" for s in r["citations"]["uncited"]))
    if r["citations"]["invalid"]:
        st.warning(f"⚠ Invalid citation numbers: {', '.join(map(str, r['citations']['invalid']))}")
    if r["sources"]:
        st.markdown("**Sources**")
        for s in r["sources"]:
            st.markdown(f"[{s['n']}] {source_label(s)} <small>· relevance {s['score']:.2f}</small>",
                        unsafe_allow_html=True)
    if diagnostic:
        show_diagnostics(r)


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
            if st.button(q):
                clicked = q

question = st.chat_input("Ask about LLM application security…") or clicked
if question:
    examples.empty()
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the corpus…"):
            try:
                turn = {"question": question, "result": ask(question), "error": None}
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
    st.metric("Total tokens", sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in done))
    # a callback runs before the next rerun, so the cleared history renders at once
    st.button("Clear conversation", on_click=history.clear)
