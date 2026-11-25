from src import pipeline
from src.generate import REFUSAL, SYSTEM_PROMPT, build_messages, check_citations
from src.retrieve import children_to_parents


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


def _scored(pid, score):
    return {**_parent(pid), "score": score, "child_ids": []}


def test_ask_refuses_low_score_without_calling_llm(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.4)], [_hit("a1", "A", 0.4)]))
    monkeypatch.setattr(pipeline, "generate", lambda m: (_ for _ in ()).throw(AssertionError("LLM called")))
    r = pipeline.ask("What is the capital of France?")
    assert r["answer"] == REFUSAL and r["refused"] == "low_score" and r["sources"] == []
    assert r["chunks"] == [_hit("a1", "A", 0.4)]


def test_ask_keeps_only_cited_sources_with_original_numbers(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([_scored("A", 0.8), _scored("B", 0.7)], []))
    monkeypatch.setattr(pipeline, "generate", lambda m: {
        "text": "Answer [2].\n\nUncited claim that is long enough here.", "prompt_tokens": 1, "completion_tokens": 1})
    r = pipeline.ask("q")
    assert [s["n"] for s in r["sources"]] == [2] and r["refused"] is None
    assert r["citations"] == {"invalid": [], "uncited": ["Uncited claim that is long enough here."]}
