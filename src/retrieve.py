"""Pipeline step 6: retrieval. Vector + BM25 search over the small children, fused with Reciprocal Rank Fusion,
then mapped to their big parents (small-to-big). A cross-encoder scores every candidate: its score drives the
refusal gate, and it reorders the candidates only with RERANK_REORDER (measured worse on this corpus).

USE_HYBRID / USE_RERANK / RERANK_REORDER are read from config on every call so the eval can flip them at runtime.
"""
import json
import re
import time
from functools import lru_cache

import numpy as np

from src import config


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def with_section(text, meta):
    # contextual header: a chunk rarely repeats its own "LLM06:2026 ..." title, so BM25 and the reranker see it here
    return f"{meta['section']}\n{text}" if meta.get("section") else text


@lru_cache(maxsize=None)
def _embedder():
    from sentence_transformers import SentenceTransformer  # heavy import, keep pure functions importable fast
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=None)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


@lru_cache(maxsize=None)
def _collection():
    import chromadb
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma")).get_collection("children")


@lru_cache(maxsize=None)
def _parents():
    return json.loads((config.INDEX_DIR / "parents.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _corpus():
    # shortcut: whole corpus + BM25 index in memory (625 children), move BM25 to a search engine at ~100k chunks
    from rank_bm25 import BM25Okapi
    got = _collection().get(include=["documents", "metadatas", "embeddings"])
    return {"ids": got["ids"], "texts": got["documents"], "metas": got["metadatas"],
            "emb": np.asarray(got["embeddings"], dtype=np.float32),  # normalized at ingest: dot = cosine
            "row": {cid: i for i, cid in enumerate(got["ids"])},
            "bm25": BM25Okapi([tokenize(with_section(t, m)) for t, m in zip(got["documents"], got["metadatas"])])}


def embed(text):
    """Normalized embedding of text (dot = cosine). Callers add config.QUERY_PREFIX themselves for passage search."""
    return _embedder().encode(text, normalize_embeddings=True)


def vector_search(qvec, n):
    """Ids of the n children nearest to the (normalized) query vector, best first."""
    return _collection().query(query_embeddings=[qvec.tolist()], n_results=n, include=[])["ids"][0]


def bm25_search(question, n):
    """Ids of the n best BM25 matches, best first; children sharing no term are dropped."""
    c = _corpus()
    scores = c["bm25"].get_scores(tokenize(question))
    return [c["ids"][i] for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]


def rrf_fuse(rankings, k):
    """Reciprocal Rank Fusion: [(id, sum of 1/(k + rank))] best first, ties kept in order of first appearance."""
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])  # sort is stable, dict keeps first-appearance order


def children_to_parents(child_hits, parents, max_parents=config.MAX_PARENTS):
    """Map best-first child hits to distinct parents, each scored by its best child."""
    out = {}
    for hit in child_hits:
        pid = hit["parent_id"]
        if pid not in out:
            if len(out) == max_parents:
                continue  # later hits may still belong to an already chosen parent
            out[pid] = {**parents[pid], "score": hit["score"], "child_ids": []}
        out[pid]["child_ids"].append(hit["id"])
    return list(out.values())


def retrieve(question):
    """(parents, all candidate hits best first, timings_ms). hit["score"] is the rerank probability with USE_RERANK
    (the refusal gate reads it), cosine without it."""
    hybrid, rerank, reorder = config.USE_HYBRID, config.USE_RERANK, config.RERANK_REORDER
    t0 = time.perf_counter()
    c = _corpus()
    qvec = embed(config.QUERY_PREFIX + question)
    vec_ids = vector_search(qvec, config.CANDIDATES)
    bm_ids = bm25_search(question, config.CANDIDATES) if hybrid else []
    fused = dict(rrf_fuse([vec_ids, bm_ids], config.RRF_K)) if hybrid else {}
    pool = list(fused) if hybrid else vec_ids  # already in RRF order / vector order
    rows = [c["row"][cid] for cid in pool]
    cosines = c["emb"][rows] @ qvec  # every candidate gets a cosine, BM25-only ones included
    vrank = {cid: r for r, cid in enumerate(vec_ids, 1)}
    brank = {cid: r for r, cid in enumerate(bm_ids, 1)}
    hits = [{"id": cid, "text": c["texts"][row], **c["metas"][row], "vector_score": float(cos),
             "vector_rank": vrank.get(cid), "bm25_rank": brank.get(cid),
             "rrf_score": fused.get(cid) if hybrid else None, "rerank_score": None}
            for cid, row, cos in zip(pool, rows, cosines)]
    t1 = time.perf_counter()
    if rerank and hits:
        logits = _reranker().predict([(question, with_section(h["text"], h)) for h in hits])
        for h, logit in zip(hits, logits):
            h["rerank_score"] = float(1 / (1 + np.exp(-logit)))  # this model's CrossEncoder returns raw logits
    if rerank and reorder and hits:
        by_rerank = [h["id"] for h in sorted(hits, key=lambda h: -h["rerank_score"])]
        # the MS MARCO reranker ignores identifiers like "LLM06"; fusing with the hybrid order keeps BM25's exact matches
        final = dict(rrf_fuse([by_rerank, pool], config.RRF_K)) if hybrid else {cid: -i for i, cid in enumerate(by_rerank)}
        hits.sort(key=lambda h: -final[h["id"]])
    t2 = time.perf_counter()
    for h in hits:
        h["score"] = h["rerank_score"] if rerank else h["vector_score"]
    parents = children_to_parents(hits[:config.TOP_K_CHILDREN], _parents())
    return parents, hits, {"retrieval": round((t1 - t0) * 1000), "rerank": round((t2 - t1) * 1000)}
