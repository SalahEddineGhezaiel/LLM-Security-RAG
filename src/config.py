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
# Ablation switches: read at call time (config.USE_HYBRID), so the eval can flip them at runtime.
USE_HYBRID = True  # vector + BM25 fused with Reciprocal Rank Fusion; False = vector only
USE_RERANK = True  # cross-encoder scores every candidate and its score drives the refusal gate (no reordering)
# also reorder by the cross-encoder (RRF-fused with the hybrid order, or pure rerank order without hybrid).
# Measured worse on this corpus (hit@4 92% vs 96%): kept for the ablation
RERANK_REORDER = False
CANDIDATES = 20  # taken from each retriever before fusion
RRF_K = 60  # standard RRF constant: damps the gap between rank 1 and rank 2
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_CHILDREN = 8  # children kept after the final ordering, before mapping to parents
MAX_PARENTS = 4  # distinct parents sent to the LLM
# Below these the best chunk is too weak to answer from, so the LLM is not called. See eval/results.md.
# sigmoid of logit -6, used when USE_RERANK: midpoint of the measured gap (unanswerable <= -8.3, answerable >= -3.5)
MIN_RERANK_SCORE = 0.0025
MIN_RETRIEVAL_SCORE = 0.65  # cosine fallback when not USE_RERANK

# Generation (Groq). llama-3.3-70b-versatile is no longer served; gpt-oss-120b is Groq's largest general chat model.
LLM_MODEL = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.1
LLM_REASONING_EFFORT = "low"  # gpt-oss is a reasoning model: hidden reasoning tokens cost latency

# Query rewriting: a follow-up ("how do I mitigate it?") becomes a standalone question before retrieval.
REWRITE_MODEL = "openai/gpt-oss-20b"  # resolving references is an easy task: the small model is enough
REWRITE_TURNS = 3  # previous turns shown to the rewriter

# Semantic cache: a question meaning the same as one already answered (same corpus) skips retrieval and the LLM.
USE_CACHE = True  # ablation switch, read at call time: the eval turns it off
CACHE_DIR = ROOT / "storage" / "cache"  # outside INDEX_DIR, which ingest wipes
# cosine between the two questions. Eval: 0.93 is the lowest with zero false hits, but its margin is 0.005
# and it gains nothing on the golden set, so 0.95 stays
CACHE_MIN_SIMILARITY = 0.95
