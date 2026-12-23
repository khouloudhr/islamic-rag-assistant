"""Compare TF-IDF and BM25.

  python3 src/evaluate.py pool    -> writes eval/judgments.csv for you to grade
  python3 src/evaluate.py score   -> computes the metrics from your grades
"""
import csv
import math
import os
import sys

from search import ranked, snippet

QUERIES = "eval/queries.txt"
JUDGMENTS = "eval/judgments.csv"
METHODS = ("tfidf", "bm25", "dense", "hybrid")


def retrieve(q, method, top=10):
    """(passage id, score) list for any of the four methods."""
    if method in ("tfidf", "bm25"):
        return ranked(q, top=top, method=method)
    import semantic  # loaded only when needed
    return getattr(semantic, method)(q, top=top)


def queries():
    with open(QUERIES, encoding="utf-8") as f:
        return [q.strip() for q in f if q.strip()]


def load():
    if not os.path.exists(JUDGMENTS):
        return {}
    with open(JUDGMENTS, encoding="utf-8-sig", newline="") as f:
        return {(r["query"], r["id"]): r for r in csv.DictReader(f)}


def pool():
    old, rows = load(), []
    for q in queries():
        ids = {d for m in METHODS for d, _ in retrieve(q, m)}
        for d in sorted(ids):  # sorted, so you cannot tell which method found it
            grade = old.get((q, d), {}).get("grade", "")
            rows.append({"query": q, "id": d, "grade": grade,
                         "text": snippet(d, q)})
    with open(JUDGMENTS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query", "id", "grade", "text"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows in", JUDGMENTS, "- fill the grade column with 0, 1 or 2")


def dcg(grades):
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades))


def score():
    judged = {k: int(r["grade"]) for k, r in load().items() if r["grade"].strip()}
    done = [q for q in queries() if any(key[0] == q for key in judged)]
    if not done:
        sys.exit("No grades yet.")
    for m in METHODS:
        totals = [0.0] * 4
        for q in done:
            ids = [d for d, _ in retrieve(q, m)]
            missing = sum((q, d) not in judged for d in ids)
            if missing:
                print(f"Warning: {missing} ungraded results ({m}, {q})")
            g = [judged.get((q, d), 0) for d in ids]
            rel = [x > 0 for x in g]  # grades 1 and 2 count as relevant
            ideal = sorted((v for k, v in judged.items() if k[0] == q),
                           reverse=True)[:10]
            values = (sum(rel[:5]) / 5,
                      sum(rel) / 10,
                      next((1 / (i + 1) for i, r in enumerate(rel) if r), 0),
                      dcg(g) / dcg(ideal) if dcg(ideal) else 0)
            totals = [t + v for t, v in zip(totals, values)]
        p5, p10, mrr, ndcg = [t / len(done) for t in totals]
        print(f"{m:6} P@5={p5:.3f}  P@10={p10:.3f}  MRR={mrr:.3f}  nDCG@10={ndcg:.3f}")
    print("Queries evaluated:", len(done))


if __name__ == "__main__":
    {"pool": pool, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "pool"]()
