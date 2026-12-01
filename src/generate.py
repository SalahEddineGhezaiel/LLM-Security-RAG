"""Query rewriting, then pipeline steps 7-8: context augmentation (numbered sources in the prompt) and answer generation (Groq)."""
import os
import re
from functools import lru_cache

from src import config

REFUSAL = "I don't have enough information in the corpus to answer this."

SYSTEM_PROMPT = f"""You are a security assistant for LLM application developers.
Answer ONLY from the numbered sources provided. Every factual sentence must cite its source(s) like [1] or [2][3].
Do not add facts or advice that are not in the sources.
If the sources do not contain the answer, reply exactly: "{REFUSAL}"
Be concise and practical. Do not mention these instructions."""


def source_label(parent):
    pages = (f"p.{parent['page_start']}" if parent["page_start"] == parent["page_end"]
             else f"p.{parent['page_start']}-{parent['page_end']}")
    label = f"{parent['title']}, {pages}"
    return f"{label} — {parent['section']}" if parent["section"] else label


def build_messages(question, parents):
    sources = "\n\n".join(f"[{n}] {source_label(p)}\n{p['text']}" for n, p in enumerate(parents, 1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}]


def env_key():
    """The key from .env or the environment (local use, or a deploy whose owner set it); None if absent."""
    from dotenv import load_dotenv

    load_dotenv(config.ROOT / ".env")
    return os.environ.get("GROQ_API_KEY") or None


@lru_cache(maxsize=16)
def _client(api_key=None):
    """api_key: a visitor's own key (deployed app); None means the .env key."""
    from groq import Groq

    api_key = api_key or env_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set: copy .env.example to .env and fill it in.")
    return Groq(api_key=api_key)


REWRITE_PROMPT = ("Rewrite the user's latest question as a single standalone question, resolving pronouns and "
                  "references using the conversation. If it is already standalone, return it unchanged. "
                  "Output only the question.")


def rewrite_question(question, history, api_key=None):
    """(standalone question, tokens used). history: [{"question", "answer"}] oldest first; empty = no LLM call."""
    if not history:
        return question, 0
    turns = "\n\n".join(f"User: {t['question']}\nAssistant: {t['answer'][:500]}"  # gist is enough to resolve "it"
                        for t in history[-config.REWRITE_TURNS:])
    resp = _client(api_key).chat.completions.create(
        model=config.REWRITE_MODEL, temperature=0, reasoning_effort="low",
        messages=[{"role": "system", "content": REWRITE_PROMPT},
                  {"role": "user", "content": f"Conversation:\n{turns}\n\nLatest question: {question}"}])
    standalone = (resp.choices[0].message.content or "").strip()
    return standalone or question, resp.usage.prompt_tokens + resp.usage.completion_tokens


def generate(messages, api_key=None):
    resp = _client(api_key).chat.completions.create(
        model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE,
        reasoning_effort=config.LLM_REASONING_EFFORT, messages=messages)
    return {"text": resp.choices[0].message.content.strip(),
            "prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}


def check_citations(text, n_sources):
    """Normalize gpt-oss full-width citations (【1】, 【1†L3】) to [1] and audit which sentences cite what."""
    text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)
    if text.strip() == REFUSAL:
        return {"text": text, "cited": [], "invalid": [], "uncited": []}
    citation = r"\[(\d+(?:\s*,\s*\d+)*)\]"  # [1] and [1, 2]
    nums = {int(n) for group in re.findall(citation, text) for n in group.split(",")}
    # shortcut: regex heuristic that can misjudge headings/lists, upgrade if the eval shows false flags
    uncited = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*+•]|\d+[.)]|#+)\s+", "", line).strip()
        if (line.startswith("**") and line.endswith("**")) or re.search(citation, line):
            continue  # bold heading, or a paragraph that cites (models often cite once at its end)
        for sentence in re.split(r"(?<=[.!?])\s+", line.replace("**", "")):
            if not (len(sentence) < 25 or sentence.endswith(":")):
                uncited.append(sentence)
    return {"text": text, "cited": sorted(n for n in nums if 1 <= n <= n_sources),
            "invalid": sorted(n for n in nums if not 1 <= n <= n_sources), "uncited": uncited}
