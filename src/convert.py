"""Convert the raw files in data/raw into one data/passages.jsonl."""
import json
import re
from collections import Counter

RAW = "data/raw"
MAX_WORDS = 200  # maximum length of a Seerah passage


def quran():
    with open(f"{RAW}/quran.txt", encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) == 3:  # skips blank and comment lines
                s, a, text = parts
                yield f"quran-{s}-{a}", "ar", text, f"Quran {s}:{a}"


def hadith(edition, book):
    lang = "ar" if edition.startswith("ara") else "en"
    with open(f"{RAW}/{edition}.json", encoding="utf-8") as f:
        for h in json.load(f)["hadiths"]:
            text = h["text"].strip()
            if text:
                n = h["hadithnumber"]
                yield f"{edition}-{n}", lang, text, f"{book}, hadith {n}"


def seerah():
    with open(f"{RAW}/seerah.txt", encoding="utf-8") as f:
        body = f.read().split("#META#Header#End#")[-1]
    paragraphs, heading = [], ""

    def add(raw):
        # remove page numbers, milestones and other markup
        clean = re.sub(r"PageV\w+P\w+|ms[A-Z]?\d+|[~#|%@*]+", " ", raw)
        words = clean.split()
        if words:
            paragraphs.append((heading, words))

    current = ""
    for line in body.splitlines():
        if line.startswith("~~"):  # continuation of a paragraph
            current += " " + line[2:]
            continue
        add(current)
        current = ""
        if line.startswith("###"):  # section title
            heading = " ".join(re.sub(r"PageV\w+P\w+|ms\d+|[#|$]+", " ", line).split())
        else:
            current = line
    add(current)

    # join short neighbouring paragraphs (such as poetry lines) of one section
    sections = []
    for title, words in paragraphs:
        if sections and sections[-1][0] == title:
            sections[-1][1].extend(words)
        else:
            sections.append((title, list(words)))

    n = 0
    for title, words in sections:
        for i in range(0, len(words), MAX_WORDS):
            n += 1
            source = "Sirat Ibn Hisham" + (f", {title}" if title else "")
            yield f"seerah-{n}", "ar", " ".join(words[i:i + MAX_WORDS]), source


def main():
    sources = {
        "quran": quran(),
        "ara-bukhari": hadith("ara-bukhari", "Sahih al-Bukhari"),
        "eng-bukhari": hadith("eng-bukhari", "Sahih al-Bukhari"),
        "ara-muslim": hadith("ara-muslim", "Sahih Muslim"),
        "eng-muslim": hadith("eng-muslim", "Sahih Muslim"),
        "seerah": seerah(),
    }
    counts = Counter()
    with open("data/passages.jsonl", "w", encoding="utf-8") as out:
        for name, rows in sources.items():
            for pid, lang, text, source in rows:
                row = {"id": pid, "lang": lang, "text": text, "source": source}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[name] += 1
    for name, c in counts.items():
        print(f"{name:12} {c}")
    print(f"{'TOTAL':12} {sum(counts.values())}")


if __name__ == "__main__":
    main()
