"""Build a positional inverted index: term -> {passage id: [positions]}."""
import json
from collections import defaultdict


def build(path="data/tokens.jsonl"):
    index = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            # positions start at 1 and are counted after stop word removal
            for pos, term in enumerate(p["tokens"], start=1):
                index[term].setdefault(p["id"], []).append(pos)
    return index


def main():
    index = build()
    with open("data/index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    print("Terms:", len(index))
    for term in ["fast", "صيم"]:
        postings = index.get(term, {})
        print(term, "-> df =", len(postings), list(postings.items())[:3])


if __name__ == "__main__":
    main()
