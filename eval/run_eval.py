"""Evaluation harness: retrieval ablation, follow-up rewriting, cache threshold, end-to-end answers, cache savings.

Run from the project root:
  python -m eval.run_eval            all five parts (calls Groq)
  python -m eval.run_eval --no-llm   parts 1 and 3 only (free: embeddings and reranker run locally)
Writes eval/results.json (raw per-question data) and eval/results.md (tables + observations).
"""
import argparse
import gc
import json
import math
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import groq
from chromadb.api.client import SharedSystemClient

from src import cache, config
from src.generate import rewrite_question
from src.pipeline import ask, min_score
from src.retrieve import embed, retrieve

EVAL_DIR = Path(__file__).resolve().parent
# (name, USE_HYBRID, USE_RERANK, RERANK_REORDER); USE_RERANK alone = cross-encoder gate, hybrid order kept
ABLATIONS = [("Vector only", False, False, False), ("+ Hybrid (BM25 + RRF)", True, False, False),
             ("+ Cross-encoder gate (final)", True, True, False), ("+ Reorder by cross-encoder", True, True, True),
             ("Vector + reorder by cross-encoder", False, True, True)]
FINAL = {"USE_HYBRID": True, "USE_RERANK": True, "RERANK_REORDER": False}  # parts 2, 4 and 5
CACHE_THRESHOLDS = [0.88, 0.90, 0.92, 0.93, 0.94, 0.95]
CACHE_DEMO = {"a10": "What does denial of wallet mean?", "a16": "How does NIST define confabulation?",
              "a22": "Explain typoglycemia attacks."}  # answerable id -> same-meaning paraphrase


def matches(doc, expected):
    """Same file and the doc's page range intersects the expected pages."""
    return any(doc["source"] == e["source"] and any(doc["page_start"] <= p <= doc["page_end"] for p in e["pages"])
               for e in expected)


def first_match_rank(parents, expected):
    return next((i for i, p in enumerate(parents, 1) if matches(p, expected)), None)


@contextmanager
def flags(**values):
    """Temporarily set config attributes; the pipeline reads them at call time."""
    old = {k: getattr(config, k) for k in values}
    try:
        for k, v in values.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def with_retry(fn, *args):
    for wait in (5, 10, 20, 40, None):
        try:
            result = fn(*args)
            time.sleep(1)  # stay under Groq's free-tier rate limit
            return result
        except groq.RateLimitError:
            if wait is None:
                raise
            print(f"  rate limited, retrying in {wait}s")
            time.sleep(wait)


def logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)  # a float sigmoid saturates to 0 or 1 only far beyond this corpus's logits
    return math.log(p / (1 - p))


def best_threshold(pos, neg):
    """Threshold maximising refusal accuracy (refuse when score < t): the midpoint of the best (widest on ties) gap
    between consecutive distinct scores. shortcut: ignores 'refuse nothing' / 'refuse everything', fine while the
    unanswerable set is non-empty and scores overlap at most partially."""
    scores = sorted(set(pos + neg))
    best = None
    for lo, hi in zip(scores, scores[1:]):
        t = (lo + hi) / 2
        acc = (sum(s >= t for s in pos) + sum(s < t for s in neg)) / (len(pos) + len(neg))
        if best is None or (acc, hi - lo) > (best["accuracy"], best["width"]):
            best = {"threshold": round(t, 4), "accuracy": acc, "interval": [lo, hi], "width": hi - lo}
    return best


# ---------- part 1: retrieval ablation (no LLM) ----------

def ablation(golden):
    qs = [(q, True) for q in golden["answerable"]] + [(q, False) for q in golden["unanswerable"]]
    rows = []
    for name, hybrid, rerank, reorder in ABLATIONS:
        print(f"[1] {name}")
        with flags(USE_HYBRID=hybrid, USE_RERANK=rerank, RERANK_REORDER=reorder, USE_CACHE=False):
            retrieve("warm-up")  # loads models, excluded from latency
            threshold = min_score()
            per_q = []
            for q, answerable in qs:
                parents, _, t = retrieve(q["question"])
                per_q.append({"id": q["id"], "answerable": answerable, "type": q.get("type"),
                              "rank": first_match_rank(parents, q["expected"]) if answerable else None,
                              "top_score": max((p["score"] for p in parents), default=0.0),
                              "parents": [[p["source"], p["page_start"], p["page_end"]] for p in parents],
                              "ms": t["retrieval"] + t["rerank"]})
        ans = [q for q in per_q if q["answerable"]]
        una = [q for q in per_q if not q["answerable"]]
        ident = [q for q in ans if q["type"] == "identifier"]
        other = [q for q in ans if q["type"] != "identifier"]
        false_ref = sum(q["top_score"] < threshold for q in ans)
        correct_ref = sum(q["top_score"] < threshold for q in una)
        rows.append({
            "config": name, "hybrid": hybrid, "rerank": rerank, "reorder": reorder, "threshold": threshold,
            "hit@1": mean(q["rank"] == 1 for q in ans), "hit@4": mean(q["rank"] is not None for q in ans),
            "mrr": mean(1 / q["rank"] if q["rank"] else 0 for q in ans),
            "hit@4_identifier": mean(q["rank"] is not None for q in ident),
            "hit@4_other": mean(q["rank"] is not None for q in other),
            "false_refusals": false_ref, "correct_refusals": correct_ref,
            "refusal_accuracy": (len(ans) - false_ref + correct_ref) / len(per_q),
            "latency_ms": mean(q["ms"] for q in per_q),
            "thresholds": threshold_analysis(ans, una, rerank), "questions": per_q})
    return rows


def threshold_analysis(ans, una, rerank):
    pos, neg = [q["top_score"] for q in ans], [q["top_score"] for q in una]
    out = {"min_answerable": min(pos), "max_unanswerable": max(neg), "gap": min(pos) - max(neg),
           "best": best_threshold(pos, neg)}
    if rerank:  # probabilities near 0 hide the gap: show it in logit space too (sigmoid is monotonic)
        out["logit"] = {"min_answerable": logit(min(pos)), "max_unanswerable": logit(max(neg)),
                        "gap": logit(min(pos)) - logit(max(neg))}
    return out


# ---------- part 3: cache threshold (no LLM) ----------

def cache_threshold(pairs):
    print("[3] cache pairs")
    rows = [{**p, "cosine": float(embed(p["a"]) @ embed(p["b"])),  # no QUERY_PREFIX, same as the cache
             "same_identifiers": cache.identifiers(p["a"]) == cache.identifiers(p["b"])} for p in pairs]
    table = [{"threshold": t,
              "true_hits": sum(r["same_meaning"] and r["same_identifiers"] and r["cosine"] >= t for r in rows),
              "false_hits": sum(not r["same_meaning"] and r["same_identifiers"] and r["cosine"] >= t for r in rows)}
             for t in CACHE_THRESHOLDS]
    risky = [r["cosine"] for r in rows if not r["same_meaning"] and r["same_identifiers"]]
    safe = [t["threshold"] for t in table if t["false_hits"] == 0]
    rec = min(safe) if safe else None
    return {"pairs": rows, "table": table, "recommended": rec,
            "max_different_meaning_cosine": max(risky, default=None),
            "same_meaning_total": sum(r["same_meaning"] for r in rows)}


# ---------- part 2: follow-ups (LLM) ----------

def followups(golden):
    rows = []
    for f in golden["followups"]:
        print(f"[2] {f['id']}")
        first = with_retry(ask, f["history_question"])
        standalone, tokens = with_retry(rewrite_question, f["question"],
                                        [{"question": f["history_question"], "answer": first["answer"]}])
        raw_rank = first_match_rank(retrieve(f["question"])[0], f["expected"])
        std_rank = first_match_rank(retrieve(standalone)[0], f["expected"])
        rows.append({"id": f["id"], "question": f["question"], "standalone": standalone, "rewrite_tokens": tokens,
                     "history_tokens": first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"],
                     "raw_hit@4": raw_rank is not None, "standalone_hit@4": std_rank is not None})
    return rows


# ---------- part 4: end-to-end (LLM) ----------

def end_to_end(golden):
    rows = []
    for q, answerable in [(q, True) for q in golden["answerable"]] + [(q, False) for q in golden["unanswerable"]]:
        print(f"[4] {q['id']}")
        r = with_retry(ask, q["question"])
        sources = [{k: s[k] for k in ("n", "source", "page_start", "page_end")} for s in r["sources"]]
        rows.append({"id": q["id"], "answerable": answerable, "refused": r["refused"], "top_score": r["top_score"],
                     "answer": r["answer"], "sources": sources,
                     "citation_match": any(matches(s, q["expected"]) for s in sources) if answerable else None,
                     "uncited": len(r["citations"]["uncited"]), "invalid": r["citations"]["invalid"],
                     "usage": r["usage"], "timings_ms": r["timings_ms"]})
    ans = [r for r in rows if r["answerable"]]
    answered = [r for r in rows if r["refused"] is None]
    called = [r for r in rows if r["refused"] != "low_score"]  # the LLM ran
    return {"questions": rows, "summary": {
        "answered_rate_answerable": mean(r["refused"] is None for r in ans),
        "correct_refusal_rate_unanswerable": mean(r["refused"] is not None for r in rows if not r["answerable"]),
        "citation_match_rate": mean(r["citation_match"] for r in answered if r["answerable"]) if answered else 0,
        "mean_uncited": mean(r["uncited"] for r in answered) if answered else 0,
        "pct_fully_cited": mean(r["uncited"] == 0 for r in answered) if answered else 0,
        "llm_calls": len(called),
        "mean_tokens": {k: mean(r["usage"][k] for r in called) for k in ("prompt_tokens", "completion_tokens")},
        "mean_timings_ms": {k: mean(r["timings_ms"][k] for r in called) for k in called[0]["timings_ms"]}}}


# ---------- part 5: cache savings (LLM) ----------

def cache_demo(golden):
    by_id = {q["id"]: q["question"] for q in golden["answerable"]}
    tmp, old_dir = tempfile.mkdtemp(prefix="rag-cache-eval-"), config.CACHE_DIR
    rows = []
    try:
        config.CACHE_DIR = Path(tmp)
        cache._collection.cache_clear()  # the collection is lru_cached: reopen it in the temp dir
        with flags(USE_CACHE=True):
            for qid, paraphrase in CACHE_DEMO.items():
                for kind, question in (("first", by_id[qid]), ("repeat", by_id[qid]), ("paraphrase", paraphrase)):
                    print(f"[5] {qid} {kind}")
                    t0 = time.perf_counter()
                    r = with_retry(ask, question)
                    rows.append({"id": qid, "kind": kind, "question": question, "hit": r["cached"] is not None,
                                 "similarity": r["cached"]["similarity"] if r["cached"] else None,
                                 "saved_tokens": r["saved_tokens"], "usage": r["usage"],
                                 "wall_ms": (time.perf_counter() - t0) * 1000})
    finally:
        config.CACHE_DIR = old_dir
        cache._collection.cache_clear()
        # Windows keeps Chroma's sqlite files locked until its systems stop; this also closes the index client,
        # which is fine because this part runs last
        SharedSystemClient.clear_system_cache()
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    hits, misses = [r for r in rows if r["hit"]], [r for r in rows if not r["hit"]]
    return {"questions": rows, "hits": len(hits), "calls": len(rows), "tokens_saved": sum(r["saved_tokens"] for r in hits),
            "mean_ms_miss": mean(r["wall_ms"] for r in misses) if misses else None,
            "mean_ms_hit": mean(r["wall_ms"] for r in hits) if hits else None,
            "temp_dir_removed": not Path(tmp).exists()}


# ---------- report ----------

def pct(x):
    return f"{x * 100:.0f}%"


def markdown(res):
    out = [f"# Evaluation results\n\n_Generated {res['config']['timestamp']} by `python -m eval.run_eval"
           f"{' --no-llm' if res['no_llm'] else ''}`._\n", "## 1. Retrieval ablation (answerable: 26, unanswerable: 8)\n",
           "| Config | hit@1 | hit@4 | MRR | hit@4 identifier | hit@4 other | threshold | false refusals | "
           "correct refusals | refusal accuracy | latency ms |", "|" + "---|" * 11]
    for r in res["ablation"]:
        out.append(f"| {r['config']} | {pct(r['hit@1'])} | {pct(r['hit@4'])} | {r['mrr']:.3f} | "
                   f"{pct(r['hit@4_identifier'])} | {pct(r['hit@4_other'])} | {r['threshold']} | {r['false_refusals']} | "
                   f"{r['correct_refusals']} | {pct(r['refusal_accuracy'])} | {r['latency_ms']:.0f} |")
    out += ["\n### Threshold analysis (top parent score)\n",
            "| Config | scoring | min answerable | max unanswerable | gap | best threshold | accuracy at best | "
            "logit min answerable | logit max unanswerable | logit gap |",
            "|" + "---|" * 10]
    for r in res["ablation"]:
        t, lg = r["thresholds"], r["thresholds"].get("logit")
        logits = f"{lg['min_answerable']:.2f} | {lg['max_unanswerable']:.2f} | {lg['gap']:+.2f}" if lg else " | | "
        out.append(f"| {r['config']} | {'cross-encoder prob' if r['rerank'] else 'cosine'} | {t['min_answerable']:.4f} | "
                   f"{t['max_unanswerable']:.4f} | {t['gap']:+.4f} | {t['best']['threshold']} | {pct(t['best']['accuracy'])} | "
                   f"{logits} |")
    c = res["cache"]
    out += ["\n## 3. Cache threshold (identifier gate + cosine)\n",
            f"{c['same_meaning_total']} same-meaning pairs, {len(c['pairs']) - c['same_meaning_total']} different-meaning pairs.\n",
            "| Threshold | true hits | false hits |", "|---|---|---|"]
    out += [f"| {t['threshold']} | {t['true_hits']} / {c['same_meaning_total']} | {t['false_hits']} |" for t in c["table"]]
    out += ["\n| a | b | same meaning | cosine | same identifiers |", "|---|---|---|---|---|"]
    out += [f"| {p['a']} | {p['b']} | {p['same_meaning']} | {p['cosine']:.3f} | {p['same_identifiers']} |" for p in c["pairs"]]
    if not res["no_llm"]:
        out += ["\n## 2. Follow-up rewriting\n", "| id | follow-up | standalone | raw hit@4 | standalone hit@4 | rewrite tokens |",
                "|" + "---|" * 6]
        out += [f"| {f['id']} | {f['question']} | {f['standalone']} | {f['raw_hit@4']} | {f['standalone_hit@4']} | "
                f"{f['rewrite_tokens']} |" for f in res["followups"]]
        s = res["e2e"]["summary"]
        out += ["\n## 4. End-to-end (final config, cache off)\n", "| Metric | Value |", "|---|---|",
                f"| answered (answerable) | {pct(s['answered_rate_answerable'])} |",
                f"| correct refusals (unanswerable) | {pct(s['correct_refusal_rate_unanswerable'])} |",
                f"| citation matches expected (answered) | {pct(s['citation_match_rate'])} |",
                f"| mean uncited sentences per answer | {s['mean_uncited']:.2f} |",
                f"| answers with no uncited sentence | {pct(s['pct_fully_cited'])} |",
                f"| mean prompt / completion tokens ({s['llm_calls']} LLM calls) | "
                f"{s['mean_tokens']['prompt_tokens']:.0f} / {s['mean_tokens']['completion_tokens']:.0f} |"]
        out += [f"| mean {k} ms (LLM calls) | {v:.0f} |" for k, v in s["mean_timings_ms"].items()]
        d = res["cache_demo"]
        out += ["\n## 5. Cache savings\n", "| Metric | Value |", "|---|---|", f"| cache hits | {d['hits']} / {d['calls']} |",
                f"| tokens saved | {d['tokens_saved']} |", f"| mean ms miss | {d['mean_ms_miss']:.0f} |",
                f"| mean ms hit | {d['mean_ms_hit']:.0f} |" if d["mean_ms_hit"] is not None else "| mean ms hit | n/a |"]
        out += ["\n| Question | Result |", "|---|---|"]
        out += [f"| {r['id']} {r['kind']}: {r['question']} | "
                + (f"hit (similarity {r['similarity']:.3f})" if r["hit"] else "miss") + " |" for r in d["questions"]]
    out += ["\n## Observations\n"] + [f"- {o}" for o in observations(res)]
    return "\n".join(out) + "\n"


def observations(res):
    ab = {r["config"]: r for r in res["ablation"]}
    vec, hyb, fin, reo, vreo = (ab[a[0]] for a in ABLATIONS)
    obs = [f"Hybrid search moves identifier hit@4 from {pct(vec['hit@4_identifier'])} to {pct(hyb['hit@4_identifier'])} "
           f"and overall hit@4 from {pct(vec['hit@4'])} to {pct(hyb['hit@4'])}.",
           f"Reordering by the cross-encoder: hit@4 {pct(reo['hit@4'])} vs {pct(fin['hit@4'])} with hybrid order "
           f"(identifier {pct(reo['hit@4_identifier'])} vs {pct(fin['hit@4_identifier'])}, MRR {reo['mrr']:.3f} vs "
           f"{fin['mrr']:.3f}); without hybrid, hit@4 {pct(vreo['hit@4'])} vs {pct(vec['hit@4'])} for vector only.",
           f"The cross-encoder gate costs {fin['latency_ms'] - hyb['latency_ms']:.0f} ms more retrieval latency per "
           f"question than hybrid alone."]
    for r in (hyb, fin):
        t, lg = r["thresholds"], r["thresholds"].get("logit")
        sep = "separates" if t["gap"] > 0 else "does not cleanly separate"
        obs.append(f"{r['config']}: the top score {sep} answerable from unanswerable (gap {t['gap']:+.4f}"
                   + (f", {lg['gap']:+.2f} in logits" if lg else "") + "); "
                   f"best threshold {t['best']['threshold']} gives {pct(t['best']['accuracy'])} refusal accuracy "
                   f"vs {pct(r['refusal_accuracy'])} at the configured {r['threshold']}.")
    c = res["cache"]
    if c["recommended"] is not None:
        obs.append(f"Cache: {c['recommended']} is the lowest tested threshold with no false hit; the closest "
                   f"different-meaning pair with the same identifiers is at cosine {c['max_different_meaning_cosine']:.3f}.")
    if not res["no_llm"]:
        f = res["followups"]
        obs.append(f"Rewriting follow-ups: hit@4 {sum(x['raw_hit@4'] for x in f)}/{len(f)} raw vs "
                   f"{sum(x['standalone_hit@4'] for x in f)}/{len(f)} standalone.")
        d = res["cache_demo"]
        if d["mean_ms_hit"] is not None:
            obs.append(f"Cache hits answer in {d['mean_ms_hit']:.0f} ms vs {d['mean_ms_miss']:.0f} ms for misses "
                       f"and saved {d['tokens_saved']} tokens over {d['hits']} hits.")
    return obs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="only parts 1 and 3: no Groq calls")
    args = parser.parse_args()
    golden = json.loads((EVAL_DIR / "golden.json").read_text(encoding="utf-8"))
    assert matches({"source": "x.pdf", "page_start": 3, "page_end": 5}, [{"source": "x.pdf", "pages": [5]}])
    assert not matches({"source": "x.pdf", "page_start": 3, "page_end": 5}, [{"source": "y.pdf", "pages": [4]}])
    t0 = time.perf_counter()
    res = {"no_llm": args.no_llm, "config": {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{k: getattr(config, k) for k in ("EMBED_MODEL", "RERANK_MODEL", "LLM_MODEL", "REWRITE_MODEL", "USE_HYBRID",
                                           "USE_RERANK", "RERANK_REORDER", "USE_CACHE", "CANDIDATES", "RRF_K", "TOP_K_CHILDREN",
                                           "MAX_PARENTS", "MIN_RERANK_SCORE", "MIN_RETRIEVAL_SCORE",
                                           "CACHE_MIN_SIMILARITY")}}}
    res["ablation"] = ablation(golden)
    res["cache"] = cache_threshold(golden["cache_pairs"])
    if not args.no_llm:
        with flags(**FINAL, USE_CACHE=False):
            res["followups"] = followups(golden)
            res["e2e"] = end_to_end(golden)
        with flags(**FINAL):
            res["cache_demo"] = cache_demo(golden)
        res["groq_tokens"] = (sum(f["history_tokens"] + f["rewrite_tokens"] for f in res["followups"])
                              + sum(sum(q["usage"].values()) for q in res["e2e"]["questions"])
                              + sum(sum(q["usage"].values()) for q in res["cache_demo"]["questions"]))
    res["runtime_s"] = round(time.perf_counter() - t0)
    (EVAL_DIR / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (EVAL_DIR / "results.md").write_text(markdown(res), encoding="utf-8")
    print(f"done in {res['runtime_s']}s" + (f", {res['groq_tokens']} Groq tokens" if not args.no_llm else ""))


if __name__ == "__main__":
    main()
