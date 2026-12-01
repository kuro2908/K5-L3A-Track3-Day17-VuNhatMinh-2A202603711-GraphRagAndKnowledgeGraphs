"""Offline numbers for REPORT.md (no LLM calls, no API key).

    python -m tools.lab_stats            # Part 1 corpus stats + Part 2 fixed vs heading retrieval

Part 1: pages per section, longest/shortest page, near-duplicate pairs, most common symbols.
Part 2: for every answerable question, does the top-6 of `fixed` / `heading` chunks contain a gold
page? (page recall of the retrieved slugs, i.e. what flat RAG would show the generator).
"""
from __future__ import annotations

from collections import Counter

from kb.benchmark import load_questions, page_recall
from kb.chunking import build_chunks
from kb.compile_wiki import find_near_duplicates
from kb.crawl import load_pages
from kb.retriever import Retriever


def corpus_stats() -> None:
    pages = load_pages()
    print(f"## Part 1 — corpus: {len(pages)} pages\n")
    print("| Section | Số trang |\n|---|---|")
    for sec, n in Counter(p["section"] for p in pages).most_common():
        print(f"| {sec} | {n} |")
    by_len = sorted(pages, key=lambda p: len(p["markdown"]))
    print(f"\nLongest:  {by_len[-1]['slug']} ({len(by_len[-1]['markdown'])} chars)")
    print(f"Shortest: {by_len[0]['slug']} ({len(by_len[0]['markdown'])} chars)")
    dup = find_near_duplicates(pages)
    print(f"Near-duplicate pages (5-word shingle Jaccard >= 0.5, cross-section): {len(dup)}")
    for d, c in sorted(dup.items())[:5]:
        print(f"  {d} -> {c}")
    sym = Counter(s for p in pages for s in set(p["symbols"]))
    print("Top symbols:", ", ".join(f"{s} ({n})" for s, n in sym.most_common(10)))


def chunking_comparison(k: int = 6) -> None:
    qs = [q for q in load_questions() if q["gold_pages"]]
    rets = {}
    for s in ("fixed", "heading"):
        chunks = build_chunks(s)
        rets[s] = Retriever(chunks, use_embeddings=False)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"\n{s}: {len(chunks)} chunks, median {sizes[len(sizes) // 2]} chars")
    print(f"\n## Part 2 — gold page in top-{k} chunks\n")
    print("| Câu hỏi | Type | Gold page(s) | fixed recall | heading recall |\n|---|---|---|---|---|")
    totals = {"fixed": [], "heading": []}
    for q in qs:
        cells = []
        for s in ("fixed", "heading"):
            pages = list(dict.fromkeys(h["slug"] for h in rets[s].search(q["question"], k)))
            r = page_recall(pages, q["gold_pages"])
            totals[s].append(r)
            cells.append(f"{r:.2f}")
        gold = ", ".join(g.replace("graph-nexus-", "") for g in q["gold_pages"])
        print(f"| {q['id']} | {q['type']} | {gold} | {cells[0]} | {cells[1]} |")
    for s, xs in totals.items():
        print(f"mean recall@{k} {s}: {sum(xs) / len(xs):.3f}  (any gold hit: {sum(x > 0 for x in xs)}/{len(xs)})")


if __name__ == "__main__":
    corpus_stats()
    chunking_comparison()
