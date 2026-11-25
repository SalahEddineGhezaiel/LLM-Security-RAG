"""End-to-end RAG: retrieve -> augment -> generate. `ask` is the single entry point for the CLI and the app.

Run from the project root:  python -m src.pipeline "your question"
"""
import sys
import time

from src import config
from src.generate import REFUSAL, build_messages, check_citations, generate, source_label
from src.retrieve import retrieve


def ask(question):
    t0 = time.perf_counter()
    parents, child_hits = retrieve(question)
    t1 = time.perf_counter()
    result = {"question": question, "chunks": child_hits}
    if not parents or parents[0]["score"] < config.MIN_RETRIEVAL_SCORE:
        return {**result, "answer": REFUSAL, "sources": [], "refused": "low_score", "context_ids": [],
                "citations": {"invalid": [], "uncited": []},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "timings_ms": {"retrieval": round((t1 - t0) * 1000), "generation": 0}}
    out = generate(build_messages(question, parents))
    t2 = time.perf_counter()
    check = check_citations(out["text"], len(parents))
    refused = "llm" if check["text"].strip() == REFUSAL else None
    # keep the original n so [3] in the answer still points at source 3
    sources = [{"n": n, "title": p["title"], "source": p["source"], "page_start": p["page_start"],
                "page_end": p["page_end"], "section": p["section"], "score": p["score"]}
               for n, p in enumerate(parents, 1) if n in check["cited"]]
    return {**result, "answer": check["text"], "sources": sources, "refused": refused,
            "context_ids": [p["id"] for p in parents],  # every parent the LLM read, cited or not
            "citations": {"invalid": check["invalid"], "uncited": check["uncited"]},
            "usage": {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"]},
            "timings_ms": {"retrieval": round((t1 - t0) * 1000), "generation": round((t2 - t1) * 1000)}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    r = ask(" ".join(sys.argv[1:]))
    print(r["answer"])
    if r["refused"] == "low_score":
        top = r["chunks"][0]["score"] if r["chunks"] else 0
        print(f"\nrefused: retrieval score {top:.2f} < {config.MIN_RETRIEVAL_SCORE} — LLM not called")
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
    print(f"\nretrieval {t['retrieval']} ms | generation {t['generation']} ms | "
          f"tokens {u['prompt_tokens']} prompt + {u['completion_tokens']} completion")
