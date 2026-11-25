"""Pipeline step 6: retrieval. Search the small children, return their big parents (small-to-big)."""
import json
from functools import lru_cache

from src import config


@lru_cache(maxsize=None)
def _embedder():
    from sentence_transformers import SentenceTransformer  # heavy import, keep pure functions importable fast
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=None)
def _collection():
    import chromadb
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma")).get_collection("children")


@lru_cache(maxsize=None)
def _parents():
    return json.loads((config.INDEX_DIR / "parents.json").read_text(encoding="utf-8"))


def search_children(question, k=config.TOP_K_CHILDREN):
    """Top-k children for the question, best first, score = cosine similarity."""
    vector = _embedder().encode(config.QUERY_PREFIX + question, normalize_embeddings=True)
    res = _collection().query(query_embeddings=[vector.tolist()], n_results=k)
    return [{"id": i, "text": t, "score": 1 - d, **m}
            for i, t, d, m in zip(res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0])]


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
    child_hits = search_children(question)
    return children_to_parents(child_hits, _parents()), child_hits
