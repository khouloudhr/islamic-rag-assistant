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


# length (number of terms) of every passage, and statistics per language
LENGTH = defaultdict(int)
for postings in INDEX.values():
    for d, positions in postings.items():
        LENGTH[d] += len(positions)
N = {l: sum(p["lang"] == l for p in DOCS.values()) for l in ("ar", "en")}
AVG = {l: sum(LENGTH[d] for d, p in DOCS.items() if p["lang"] == l) / max(N[l], 1)
       for l in ("ar", "en")}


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


def ranked(query, top=10, method="bm25", k1=1.5, b=0.75):
    """Rank passages with "bm25" or "tfidf"."""
    lang = language(query)
    n = N[lang]
    scores = defaultdict(float)
    for term in preprocess(query, lang):
        postings = INDEX.get(term, {})
        df = len(postings)
        for d, positions in postings.items():
            tf = len(positions)
            if method == "tfidf":
                scores[d] += (1 + math.log10(tf)) * math.log10(n / df)
            else:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                norm = k1 * (1 - b + b * LENGTH[d] / AVG[lang])
                scores[d] += idf * tf * (k1 + 1) / (tf + norm)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top]


def snippet(doc_id, query, size=40):
    """The window of words that contains the most different query terms."""
    p = DOCS[doc_id]
    lang = p["lang"]
    wanted = set(preprocess(query, language(query)))
    words = p["text"].split()
    hits = [wanted & set(preprocess(w, lang)) for w in words]
    last = max(len(words) - size, 0)
    best = max(range(last + 1),
               key=lambda i: (len(set().union(*hits[i:i + size])),
                              sum(map(len, hits[i:i + size]))))
    text = " ".join(words[best:best + size])
    return ("... " if best else "") + text + (" ..." if best < last else "")


def show(doc_id, query, score=None):
    p = DOCS[doc_id]
    extra = f"  score={score:.4f}" if score is not None else ""
    print(f"\n[{doc_id}] {p['source']}{extra}\n{snippet(doc_id, query)}")


def main():
    print('Examples: fasting AND ramadan | "night prayer" | #5(fasting,ramadan)')
    print("Plain words: BM25. Start with tfidf: to compare. Empty line to quit.")
    while query := input("\nQuery> ").strip():
        if re.search(r' AND | OR |^NOT |^#|^"', query):
            found = sorted(boolean(query))
            print(len(found), "matches")
            for d in found[:5]:
                show(d, query)
        else:
            method = "bm25"
            if query.startswith("tfidf:"):
                method, query = "tfidf", query[6:].strip()
            for d, score in ranked(query, top=5, method=method):
                show(d, query, score)


if __name__ == "__main__":
    main()
