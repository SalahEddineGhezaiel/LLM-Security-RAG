"""End-to-end RAG: rewrite -> semantic cache -> retrieve -> augment -> generate.
`ask` is the single entry point for the CLI and the app.

Run from the project root:  python -m src.pipeline "your question"
"""
import sys
import time

from src import cache, config
from src.generate import REFUSAL, build_messages, check_citations, generate, rewrite_question, source_label
from src.retrieve import embed, retrieve


def min_score():
    """Refusal threshold for the active scoring: rerank probability or cosine. Read at call time for the ablations."""
    return config.MIN_RERANK_SCORE if config.USE_RERANK else config.MIN_RETRIEVAL_SCORE


def ask(question, history=(), api_key=None):
    """history: previous turns [{"question", "answer"}], oldest first, used to make a follow-up standalone.
    api_key: a visitor's Groq key in the deployed app; None uses the .env key."""
    t0 = time.perf_counter()
    standalone, rewrite_tokens = rewrite_question(question, list(history), api_key=api_key)
    t1 = time.perf_counter()
    use_cache, vec, hit = config.USE_CACHE, None, None
    if use_cache:
        vec = embed(standalone)  # no QUERY_PREFIX: question vs question is a symmetric comparison
        hit = cache.lookup(standalone, vec)
    t2 = time.perf_counter()
    timings = {"rewrite": round((t1 - t0) * 1000), "cache": round((t2 - t1) * 1000)}
    if hit:
        stored = hit["result"]
        return {**stored, "question": question, "standalone": standalone,
                "cached": {"similarity": hit["similarity"], "cached_question": hit["cached_question"]},
                "saved_tokens": stored["usage"]["prompt_tokens"] + stored["usage"]["completion_tokens"],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "rewrite_tokens": rewrite_tokens},
                "timings_ms": {**timings, "retrieval": 0, "rerank": 0, "generation": 0}}
    parents, child_hits, retrieval_timings = retrieve(standalone)
    timings.update(retrieval_timings)
    # best evidence among the parents sent: with fused ordering the first one is not always the highest scored
    top = max((p["score"] for p in parents), default=0.0)
    result = {"question": question, "standalone": standalone, "cached": None, "saved_tokens": 0,
              "chunks": child_hits, "top_score": top}
    if top < min_score():  # refusals are not cached: this one cost no LLM call
        return {**result, "answer": REFUSAL, "sources": [], "refused": "low_score", "context_ids": [],
                "citations": {"invalid": [], "uncited": []},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "rewrite_tokens": rewrite_tokens},
                "timings_ms": {**timings, "generation": 0}}
    t0 = time.perf_counter()
    out = generate(build_messages(standalone, parents), api_key=api_key)
    t1 = time.perf_counter()
    check = check_citations(out["text"], len(parents))
    refused = "llm" if check["text"].strip() == REFUSAL else None
    # keep the original n so [3] in the answer still points at source 3
    sources = [{"n": n, "title": p["title"], "source": p["source"], "page_start": p["page_start"],
                "page_end": p["page_end"], "section": p["section"], "score": p["score"]}
               for n, p in enumerate(parents, 1) if n in check["cited"]]
    result = {**result, "answer": check["text"], "sources": sources, "refused": refused,
              "context_ids": [p["id"] for p in parents],  # every parent the LLM read, cited or not
              "citations": {"invalid": check["invalid"], "uncited": check["uncited"]},
              "usage": {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                        "rewrite_tokens": rewrite_tokens},
              "timings_ms": {**timings, "generation": round((t1 - t0) * 1000)}}
    if use_cache:
        cache.store(standalone, vec, result)
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    try:
        r = ask(" ".join(sys.argv[1:]))
    except RuntimeError as e:  # e.g. missing GROQ_API_KEY: one clear line instead of a traceback
        sys.exit(f"Error: {e}")
    print(r["answer"])
    if r["cached"]:
        print(f"\n⚡ from cache (similarity {r['cached']['similarity']:.2f}, "
              f"cached question: {r['cached']['cached_question']})")
    if r["refused"] == "low_score":
        print(f"\nrefused: best score {r['top_score']:.2g} < {min_score()} — LLM not called")
    elif r["refused"] == "llm":
        print("\nrefused by the LLM")
    if r["citations"]["uncited"]:
        print(f"\n⚠ {len(r['citations']['uncited'])} sentence(s) without citation:")
        for s in r["citations"]["uncited"]:
            print(f"  - {s}")
    if r["citations"]["invalid"]:
        print(f"\n⚠ invalid citation(s): {r['citations']['invalid']}")
    print("\nSources:")
    for s in r["sources"]:
        print(f"[{s['n']}] {source_label(s)} (score {s['score']:.2f})")
    t, u = r["timings_ms"], r["usage"]
    print("\n" + " | ".join(f"{k} {v} ms" for k, v in t.items()) + " | "
          f"tokens {u['prompt_tokens']} prompt + {u['completion_tokens']} completion + {u['rewrite_tokens']} rewrite")
