from types import SimpleNamespace

import numpy as np
import pytest

from src import cache, pipeline
from src import retrieve as retrieve_mod
from src.generate import REFUSAL, SYSTEM_PROMPT, build_messages, check_citations
from src.retrieve import children_to_parents, rrf_fuse, tokenize


def _parent(pid, page_start=3, page_end=3, section=""):
    return {"id": pid, "text": f"text of {pid}", "source": "doc.pdf", "title": "Doc",
            "section": section, "page_start": page_start, "page_end": page_end}


PARENTS = {pid: _parent(pid) for pid in ("A", "B", "C")}


def _hit(cid, pid, score):
    return {"id": cid, "text": "...", "score": score, "parent_id": pid}


def test_children_to_parents_dedupes_and_orders_by_best_child():
    hits = [_hit("b1", "B", 0.9), _hit("a1", "A", 0.8), _hit("b2", "B", 0.7), _hit("c1", "C", 0.6)]
    out = children_to_parents(hits, PARENTS, max_parents=2)
    assert [p["id"] for p in out] == ["B", "A"]
    assert out[0]["score"] == 0.9 and out[0]["child_ids"] == ["b1", "b2"]
    assert out[1]["child_ids"] == ["a1"]
    assert "score" not in PARENTS["B"]  # store not mutated


def test_tokenize_splits_ids_and_lowercases():
    assert tokenize("What is LLM01:2026 Prompt-Injection?") == ["what", "is", "llm01", "2026", "prompt", "injection"]


def test_rrf_fuse_rewards_agreement_and_keeps_tie_order():
    out = rrf_fuse([["x", "both", "y"], ["z", "both"]], k=60)
    assert out[0] == ("both", 1 / 62 + 1 / 62)  # 2nd in both lists beats 1st in only one
    assert [cid for cid, _ in out] == ["both", "x", "z", "y"]  # x and z tie at 1/61: first appearance wins
    assert dict(out)["y"] == 1 / 63


def test_retrieve_scores_with_cross_encoder_but_reorders_only_on_request(monkeypatch):
    ids = ["a1", "b1"]  # vector order: a1 first; the fake cross-encoder prefers b1
    corpus = {"ids": ids, "texts": ["ta", "tb"], "metas": [{"parent_id": "A"}, {"parent_id": "B"}],
              "emb": np.eye(2, dtype=np.float32), "row": {"a1": 0, "b1": 1}}
    monkeypatch.setattr(retrieve_mod, "_corpus", lambda: corpus)
    monkeypatch.setattr(retrieve_mod, "embed", lambda text: np.array([1, 0], dtype=np.float32))
    monkeypatch.setattr(retrieve_mod, "vector_search", lambda qvec, n: ids)
    monkeypatch.setattr(retrieve_mod, "_parents", lambda: PARENTS)
    monkeypatch.setattr(retrieve_mod, "_reranker", lambda: SimpleNamespace(predict=lambda pairs: np.array([-6.0, 2.0])))
    monkeypatch.setattr(retrieve_mod.config, "USE_HYBRID", False)
    monkeypatch.setattr(retrieve_mod.config, "USE_RERANK", True)
    for reorder, order in ((False, ["A", "B"]), (True, ["B", "A"])):
        monkeypatch.setattr(retrieve_mod.config, "RERANK_REORDER", reorder)
        parents, hits, _ = retrieve_mod.retrieve("q")
        assert [p["id"] for p in parents] == order
        assert {h["id"]: h["score"] for h in hits} == pytest.approx({"a1": 1 / (1 + np.exp(6)), "b1": 1 / (1 + np.exp(-2))})


def test_build_messages_numbers_sources_and_formats_labels():
    parents = [_parent("A", 3, 3, "LLM01:2026 Prompt Injection"), _parent("B", 4, 6, "")]
    system, user = build_messages("How to defend?", parents)
    assert system["content"] == SYSTEM_PROMPT
    assert "I don't have enough information in the corpus to answer this." in SYSTEM_PROMPT
    assert user["content"].startswith("Sources:\n[1] Doc, p.3 — LLM01:2026 Prompt Injection\ntext of A\n\n[2] Doc, p.4-6\ntext of B")
    assert user["content"].endswith("\n\nQuestion: How to defend?")


def test_check_citations_normalizes_and_flags():
    text = ("**Mitigations**\n"
            "Overview:\n"
            "- Validate inputs before use【1】. Limit tool permissions 【3†L4-L9】.\n"
            "1. Short line.\n"
            "This sentence makes a claim without any source.\n"
            "A paragraph whose first sentence has no citation. Its last one does [2, 3].\n"
            "See also [7].")
    out = check_citations(text, 3)
    assert "【" not in out["text"] and "[1]" in out["text"] and "[3]" in out["text"]
    assert out["cited"] == [1, 2, 3] and out["invalid"] == [7]
    assert out["uncited"] == ["This sentence makes a claim without any source."]


def test_check_citations_refusal_is_empty():
    out = check_citations(f"  {REFUSAL}  ", 4)
    assert out["cited"] == out["invalid"] == out["uncited"] == []


TIMINGS = {"retrieval": 5, "rerank": 7}


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(pipeline.config, "USE_CACHE", False)  # tests that cover the cache turn it back on


def _no_call(*args, **kwargs):
    raise AssertionError("must not be called")


def _scored(pid, score):
    return {**_parent(pid), "score": score, "child_ids": []}


def test_ask_refuses_low_score_without_calling_llm(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.4)], [_hit("a1", "A", 0.4)], TIMINGS))
    monkeypatch.setattr(pipeline, "generate", lambda m, **_: (_ for _ in ()).throw(AssertionError("LLM called")))
    monkeypatch.setattr(pipeline.config, "MIN_RERANK_SCORE", 0.5)
    monkeypatch.setattr(pipeline.config, "MIN_RETRIEVAL_SCORE", 0.5)
    r = pipeline.ask("What is the capital of France?")
    assert r["answer"] == REFUSAL and r["refused"] == "low_score" and r["sources"] == []
    assert r["chunks"] == [_hit("a1", "A", 0.4)]
    assert r["timings_ms"] == {"rewrite": 0, "cache": 0, **TIMINGS, "generation": 0}


def test_ask_threshold_follows_rerank_switch(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.5)], [_hit("a1", "A", 0.5)], TIMINGS))
    monkeypatch.setattr(pipeline, "generate", lambda m, **_: {"text": "Answer [1].", "prompt_tokens": 1, "completion_tokens": 1})
    monkeypatch.setattr(pipeline.config, "MIN_RERANK_SCORE", 0.3)
    monkeypatch.setattr(pipeline.config, "MIN_RETRIEVAL_SCORE", 0.65)
    monkeypatch.setattr(pipeline.config, "USE_RERANK", True)
    assert pipeline.ask("q")["refused"] is None
    monkeypatch.setattr(pipeline.config, "USE_RERANK", False)
    assert pipeline.ask("q")["refused"] == "low_score"


def test_ask_keeps_only_cited_sources_with_original_numbers(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.8), _scored("B", 0.7)], [], TIMINGS))
    monkeypatch.setattr(pipeline, "generate", lambda m, **_: {
        "text": "Answer [2].\n\nUncited claim that is long enough here.", "prompt_tokens": 1, "completion_tokens": 1})
    monkeypatch.setattr(pipeline.config, "MIN_RERANK_SCORE", 0.5)
    monkeypatch.setattr(pipeline.config, "MIN_RETRIEVAL_SCORE", 0.5)
    r = pipeline.ask("q")
    assert [s["n"] for s in r["sources"]] == [2] and r["refused"] is None
    assert r["citations"] == {"invalid": [], "uncited": ["Uncited claim that is long enough here."]}


def test_identifiers_keeps_tokens_with_digits():
    assert cache.identifiers("What is LLM01:2026?") == {"llm01", "2026"}
    assert cache.identifiers("Section 2.3 of v1.5") == {"2.3", "v1.5"}
    assert cache.identifiers("What is excessive agency?") == set()


def test_ask_retrieves_and_generates_on_the_rewritten_question(monkeypatch):
    seen = {}
    history = [{"question": "What is excessive agency?", "answer": "An LLM given too much autonomy [1]."}]
    monkeypatch.setattr(pipeline, "rewrite_question", lambda q, h, **_: ("How to mitigate excessive agency?", 42))
    monkeypatch.setattr(pipeline, "retrieve", lambda q: seen.setdefault("retrieve", q) and ([_scored("A", 0.9)], [], TIMINGS))
    monkeypatch.setattr(pipeline, "build_messages", lambda q, p: seen.setdefault("build", q) and [])
    monkeypatch.setattr(pipeline, "generate", lambda m, **_: {"text": "Limit tools [1].", "prompt_tokens": 1, "completion_tokens": 2})
    monkeypatch.setattr(pipeline.config, "MIN_RERANK_SCORE", 0.5)
    r = pipeline.ask("How do I mitigate it?", history)
    assert seen == {"retrieve": "How to mitigate excessive agency?", "build": "How to mitigate excessive agency?"}
    assert r["question"] == "How do I mitigate it?" and r["standalone"] == "How to mitigate excessive agency?"
    assert r["usage"] == {"prompt_tokens": 1, "completion_tokens": 2, "rewrite_tokens": 42}
    assert r["cached"] is None and r["saved_tokens"] == 0


def test_ask_cache_hit_skips_retrieval_and_llm(monkeypatch):
    stored = {"question": "What is LLM01?", "answer": "Prompt injection [1].", "refused": None, "sources": [],
              "usage": {"prompt_tokens": 900, "completion_tokens": 100, "rewrite_tokens": 0}}
    monkeypatch.setattr(pipeline.config, "USE_CACHE", True)
    monkeypatch.setattr(pipeline, "embed", lambda text: "vec")
    monkeypatch.setattr(cache, "lookup", lambda q, v: {"result": stored, "similarity": 0.97,
                                                       "cached_question": "What is LLM01?"})
    monkeypatch.setattr(cache, "store", _no_call)
    monkeypatch.setattr(pipeline, "retrieve", _no_call)
    monkeypatch.setattr(pipeline, "generate", _no_call)
    r = pipeline.ask("Explain LLM01")
    assert r["answer"] == "Prompt injection [1]." and r["question"] == "Explain LLM01"
    assert r["cached"] == {"similarity": 0.97, "cached_question": "What is LLM01?"} and r["saved_tokens"] == 1000
    assert r["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "rewrite_tokens": 0}
    assert r["timings_ms"]["retrieval"] == r["timings_ms"]["generation"] == 0


def test_low_score_refusal_is_not_cached(monkeypatch):
    stored = []
    monkeypatch.setattr(pipeline.config, "USE_CACHE", True)
    monkeypatch.setattr(pipeline, "embed", lambda text: "vec")
    monkeypatch.setattr(cache, "lookup", lambda q, v: None)
    monkeypatch.setattr(cache, "_collection", lambda: stored)  # real store(): an upsert here would fail loudly
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.1)], [], TIMINGS))
    monkeypatch.setattr(pipeline.config, "MIN_RERANK_SCORE", 0.5)
    r = pipeline.ask("What is the capital of France?")
    assert r["refused"] == "low_score" and stored == []
    cache.store("q", "vec", {"refused": "llm"})  # LLM refusals are skipped too
    assert stored == []
