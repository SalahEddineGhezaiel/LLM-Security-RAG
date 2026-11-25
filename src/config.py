"""Every tunable knob of the pipeline, in one place."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows, just noisy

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

# Retrieval: bge wants this instruction on queries only; documents were embedded without it.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K_CHILDREN = 8  # children searched
MAX_PARENTS = 4  # distinct parents sent to the LLM
# Below this the best chunk is too weak to answer from, so the LLM is not called. Provisional: tune in the eval phase.
MIN_RETRIEVAL_SCORE = 0.65

# Generation (Groq). llama-3.3-70b-versatile is no longer served; gpt-oss-120b is Groq's largest general chat model.
LLM_MODEL = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.1
LLM_REASONING_EFFORT = "low"  # gpt-oss is a reasoning model: hidden reasoning tokens cost latency
