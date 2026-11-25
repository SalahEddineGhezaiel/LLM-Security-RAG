from src.ingest import chunk_document, clean_pages

FILLER = "Attackers hide instructions in retrieved documents to steer the model. " * 12  # ~850 chars


def test_clean_pages_drops_headers_and_fixes_text():
    pages = [f"Page {n}\ngenai.owasp.org\nThe speciﬁc {topic} risk is\nexplained by {topic}.\n\nNew {topic} paragraph."
             for n, topic in ((3, "injection"), (4, "leakage"), (5, "agency"))]
    cleaned = clean_pages(pages)
    assert all("genai.owasp.org" not in p and "Page" not in p for p in cleaned)
    assert cleaned[0] == "The specific injection risk is explained by injection.\n\nNew injection paragraph."


def test_chunks_map_to_correct_page_and_section():
    pages = [
        "LLM01:2026 Prompt Injection\n\n" + FILLER,
        FILLER + "\n\nBEFOREMARK the first risk continues.\n\nLLM02:2026 Data Leak\n\nAFTERMARK " + FILLER,
    ]
    toc = [(1, "LLM01:2026 Prompt Injection", 10), (1, "LLM02:2026 Data Leak", 11)]
    parents, children = chunk_document("doc.pdf", "Doc", pages, 10, toc)

    def child_with(word):
        return next(c for c in children if word in c["text"])

    assert child_with("BEFOREMARK")["page_start"] == 11
    assert child_with("BEFOREMARK")["section"] == "LLM01:2026 Prompt Injection"
    assert child_with("AFTERMARK")["section"] == "LLM02:2026 Data Leak"
    assert children[0]["page_start"] == 10
    # every child points at a real parent that contains its text
    by_id = {p["id"]: p for p in parents}
    assert all(c["text"] in by_id[c["parent_id"]]["text"] for c in children)
