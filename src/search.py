"""Boolean, phrase, proximity and TF-IDF search over the positional index."""
import json
import math
import re
from collections import defaultdict

from preprocess import preprocess

with open("data/index.json", encoding="utf-8") as f:
    INDEX = json.load(f)
with open("data/passages.jsonl", encoding="utf-8") as f:
    DOCS = {p["id"]: p for p in map(json.loads, f)}


def language(query):
    return "ar" if re.search(r"[\u0600-\u06FF]", query) else "en"


def near(a, b, lang, ok):
    """Passages where some positions of a and b satisfy ok(pos_a, pos_b)."""
    pa, pb = INDEX.get(a, {}), INDEX.get(b, {})
    return {d for d in pa.keys() & pb.keys()
            if any(ok(x, y) for x in pa[d] for y in pb[d])}


def phrase(terms):
    if not terms:
        return set()
    # keep the start positions from which every following term lines up
    starts = {d: set(ps) for d, ps in INDEX.get(terms[0], {}).items()}
    for offset, term in enumerate(terms[1:], start=1):
        postings = INDEX.get(term, {})
        starts = {d: {s for s in ss if s + offset in postings.get(d, [])}
                  for d, ss in starts.items()}
    return {d for d, ss in starts.items() if ss}


def operand(text, lang, universe):
    text = text.strip()
    if text.startswith("NOT "):
        return universe - operand(text[4:], lang, universe)
    return phrase(preprocess(text.strip('"'), lang))  # one word or a phrase


def boolean(query):
    """word, "a phrase", x AND y, x OR y, x AND NOT y, #15(a,b)"""
    lang = language(query)
    universe = {d for d, p in DOCS.items() if p["lang"] == lang}
    m = re.match(r"#(\d+)\((.+),(.+)\)$", query.strip())
    if m:
        k = int(m.group(1))
        a, b = preprocess(m.group(2), lang), preprocess(m.group(3), lang)
        if not a or not b:
            return set()
        return near(a[0], b[0], lang, lambda x, y: abs(x - y) <= k) & universe
    parts = re.split(r" (AND|OR) ", query)
    result = operand(parts[0], lang, universe)
    for op, right in zip(parts[1::2], parts[2::2]):
        other = operand(right, lang, universe)
        result = result & other if op == "AND" else result | other
    return result & universe


def ranked(query, top=10):
    """score = sum of (1 + log10 tf) * log10(N / df)"""
    lang = language(query)
    n = sum(p["lang"] == lang for p in DOCS.values())
    scores = defaultdict(float)
    for term in preprocess(query, lang):
        postings = INDEX.get(term, {})
        for d, positions in postings.items():
            scores[d] += (1 + math.log10(len(positions))) * math.log10(n / len(postings))
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top]


def show(doc_id, score=None):
    p = DOCS[doc_id]
    extra = f"  score={score:.4f}" if score is not None else ""
    print(f"\n[{doc_id}] {p['source']}{extra}\n{p['text'][:300]}")


def main():
    print('Examples: fasting AND ramadan | "night prayer" | #5(fasting,ramadan)')
    print("Plain words give ranked results. Empty line to quit.")
    while query := input("\nQuery> ").strip():
        if re.search(r' AND | OR |^NOT |^#|^"', query):
            found = sorted(boolean(query))
            print(len(found), "matches")
            for d in found[:5]:
                show(d)
        else:
            for d, score in ranked(query, top=5):
                show(d, score)


if __name__ == "__main__":
    main()
