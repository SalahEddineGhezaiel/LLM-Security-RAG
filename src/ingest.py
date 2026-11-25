"""Pipeline steps 1-5: load -> clean -> parent/child chunking -> embed -> index.

Run from the project root:  python -m src.ingest
"""
import bisect
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config

# Step 1: loading

def load_pages(path, first, last):
    """Raw text of pages first..last (1-based, inclusive) plus the PDF outline."""
    with pymupdf.open(path) as doc:
        return [doc[i].get_text() for i in range(first - 1, last)], doc.get_toc()


# Step 2: parsing & preprocessing

def _line_key(line):
    # "Page 12" and "Page 13" must count as the same header line
    return re.sub(r"\d+", "#", line.strip())


def clean_pages(pages):
    """Normalize text and drop headers/footers, i.e. lines repeated on at least half of the pages."""
    pages = [unicodedata.normalize("NFKC", p) for p in pages]  # NFKC turns ligatures like "ﬁ" into "fi"
    counts = Counter(k for p in pages for k in {_line_key(l) for l in p.splitlines()})
    boilerplate = {k for k, n in counts.items() if k and n >= max(2, len(pages) // 2)}

    cleaned = []
    for page in pages:
        text = "\n".join(l.strip() for l in page.splitlines() if _line_key(l) not in boilerplate)
        text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)  # keep hyphen: born-digital PDFs break real compounds ("defense-in-depth")
        text = re.sub(r"\n{2,}", "\n\n", text)  # blank lines mark paragraphs
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # single newlines are just visual line wraps
        cleaned.append(text.strip())
    return cleaned


# Step 3: chunking & metadata

_parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.PARENT_CHARS, chunk_overlap=0,
    separators=["\n\n", ". ", " ", ""], keep_separator="end", add_start_index=True)
_child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHILD_CHARS, chunk_overlap=config.CHILD_OVERLAP,
    separators=["\n\n", ". ", " ", ""], keep_separator="end", add_start_index=True)


def join_pages(pages):
    """One string per document plus the offset where each page starts, so any chunk offset maps back to a page."""
    starts, pos = [], 0
    for p in pages:
        starts.append(pos)
        pos += len(p) + 2
    return "\n\n".join(pages), starts


def section_offsets(toc, text, page_starts, first):
    """Exact offset of each section heading (LLM01:2026 ..., 2.3. ..., top-level 1. ...) found in the PDF outline."""
    found = []
    for level, title, page in toc:
        title = unicodedata.normalize("NFKC", title).strip()
        i = page - first
        # a nested "8. ..." is a numbered step inside a section, not a section
        is_section = re.match(r"(LLM\d+|\d+\.\d+\.)\s*\S", title) or (level == 1 and re.match(r"\d+\.\s*\S", title))
        if not is_section or not 0 <= i < len(page_starts):
            continue
        end = page_starts[i + 1] if i + 1 < len(page_starts) else len(text)
        m = re.compile(r"\s+".join(map(re.escape, title.split()))).search(text, page_starts[i], end)
        found.append((m.start() if m else page_starts[i], title))  # outline says the page; fall back to its start
    return sorted(found)


def chunk_document(name, title, pages, first, toc):
    """Split into parents (context for the LLM) and children (what gets embedded), each child pointing to its parent."""
    text, starts = join_pages(pages)
    sections = section_offsets(toc, text, starts, first)
    section_keys = [off for off, _ in sections]

    def page_at(off):
        return first + bisect.bisect_right(starts, off) - 1

    def section_at(off):
        i = bisect.bisect_right(section_keys, off) - 1
        return sections[i][1] if i >= 0 else ""

    parents, children = [], []
    for pi, p in enumerate(_parent_splitter.create_documents([text])):
        p_start = p.metadata["start_index"]
        parent_id = f"{name}#p{pi}"
        meta = {"source": name, "title": title}
        parents.append({"id": parent_id, "text": p.page_content, **meta, "section": section_at(p_start),
                        "page_start": page_at(p_start), "page_end": page_at(p_start + len(p.page_content) - 1)})
        for ci, c in enumerate(_child_splitter.create_documents([p.page_content])):
            c_start = p_start + c.metadata["start_index"]
            children.append({"id": f"{parent_id}c{ci}", "text": c.page_content, "parent_id": parent_id, **meta,
                             "section": section_at(c_start), "page_start": page_at(c_start),
                             "page_end": page_at(c_start + len(c.page_content) - 1)})
    return parents, children


# Steps 4-5: embeddings, indexing & storage

def corpus_version():
    """Fingerprint of everything the index depends on. The semantic cache uses it to drop answers from an older corpus."""
    h = hashlib.sha256()
    for name in sorted(config.DOCS):
        h.update((config.RAW_DIR / name).read_bytes())
    settings = [config.DOCS, config.EMBED_MODEL, config.PARENT_CHARS, config.CHILD_CHARS, config.CHILD_OVERLAP]
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()[:16]


def build_index(parents, children):
    # heavy imports here so tests of the pure text functions above stay fast
    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBED_MODEL)
    vectors = model.encode([c["text"] for c in children], normalize_embeddings=True,
                           batch_size=64, show_progress_bar=True)

    shutil.rmtree(config.INDEX_DIR, ignore_errors=True)
    config.INDEX_DIR.mkdir(parents=True)
    collection = chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma")).create_collection(
        "children", metadata={"hnsw:space": "cosine"})
    collection.add(ids=[c["id"] for c in children],
                   documents=[c["text"] for c in children],
                   embeddings=vectors.tolist(),
                   metadatas=[{k: v for k, v in c.items() if k not in ("id", "text")} for c in children])

    # parents are only ever fetched by id, so a JSON docstore is enough
    (config.INDEX_DIR / "parents.json").write_text(
        json.dumps({p["id"]: p for p in parents}, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {"corpus_version": corpus_version(), "embed_model": config.EMBED_MODEL,
                "parents": len(parents), "children": len(children)}
    (config.INDEX_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main():
    all_parents, all_children = [], []
    for name, (title, first, last) in config.DOCS.items():
        raw, toc = load_pages(config.RAW_DIR / name, first, last)
        parents, children = chunk_document(name, title, clean_pages(raw), first, toc)
        print(f"{name}: pages {first}-{last}, {len(parents)} parents, {len(children)} children")
        all_parents += parents
        all_children += children
    print(build_index(all_parents, all_children))


if __name__ == "__main__":
    main()
