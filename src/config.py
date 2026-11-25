"""Every tunable knob of the pipeline, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "storage" / "index"  # rebuilt from scratch by every ingest run

# file -> (display title, first page, last page), 1-based inclusive. Why these ranges: data/raw/SOURCES.md
DOCS = {
    "owasp-llm-top10-2026.pdf": ("OWASP Top 10 for LLM Applications 2026", 10, 57),
    "nist-ai-600-1.pdf": ("NIST AI 600-1 Generative AI Profile", 5, 16),
    "owasp-prompt-injection-cheatsheet.pdf": ("OWASP LLM Prompt Injection Prevention Cheat Sheet", 1, 16),
}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # English corpus, 384 dims, runs fast on CPU

# Small-to-big: small children are embedded and searched, their big parent is what the LLM reads.
PARENT_CHARS = 2000
CHILD_CHARS = 400
CHILD_OVERLAP = 80
