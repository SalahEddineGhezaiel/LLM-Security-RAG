"""Semantic cache: a standalone question that means the same as one already answered, for the same corpus
version, gets the stored answer back without retrieval or an LLM call.

Entries from an older corpus_version are never deleted: they simply never match, because every lookup filters on
the current version.
"""
import hashlib
import json
import re
from functools import lru_cache

from src import config


def identifiers(text):
    """Lowercase tokens containing a digit (llm01, 2026, 2.3): "LLM01" vs "LLM02" embed almost identically."""
    return {t for t in re.findall(r"\w+(?:\.\w+)*", text.lower()) if any(c.isdigit() for c in t)}


def _key(text):
    return " ".join(sorted(identifiers(text)))


@lru_cache(maxsize=None)
def _collection():
    import chromadb
    return chromadb.PersistentClient(path=str(config.CACHE_DIR)).get_or_create_collection(
        "answers", metadata={"hnsw:space": "cosine"}, embedding_function=None)  # vectors are always passed in


@lru_cache(maxsize=None)
def _corpus_version():
    return json.loads((config.INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]


def lookup(question, vec):
    """None, or {"result", "similarity", "cached_question"} for the nearest cached question with the same identifiers."""
    col = _collection()
    if col.count() == 0:
        return None  # Chroma warns on queries against an empty collection
    got = col.query(query_embeddings=[vec.tolist()], n_results=1, include=["documents", "metadatas", "distances"],
                    where={"$and": [{"corpus_version": _corpus_version()}, {"identifiers": _key(question)}]})
    if not got["ids"][0]:
        return None
    similarity = 1 - got["distances"][0][0]  # cosine space: distance = 1 - cosine
    if similarity < config.CACHE_MIN_SIMILARITY:
        return None
    return {"result": json.loads(got["documents"][0][0]), "similarity": similarity,
            "cached_question": got["metadatas"][0][0]["question"]}


def store(question, vec, result):
    """Cache an answered result. Refusals are skipped: they are cheap (low_score) or uncertain (llm)."""
    if result["refused"] is not None:
        return
    version = _corpus_version()
    _collection().upsert(
        ids=[hashlib.sha256((version + question).encode("utf-8")).hexdigest()], embeddings=[vec.tolist()],
        documents=[json.dumps(result)],
        metadatas=[{"question": question, "corpus_version": version, "identifiers": _key(question)}])
