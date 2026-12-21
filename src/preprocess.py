"""Normalize, tokenize, remove stop words and stem every passage."""
import json
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem.isri import ISRIStemmer

nltk.download("stopwords", quiet=True)

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
porter, isri = PorterStemmer(), ISRIStemmer()


def normalize(text):
    text = DIACRITICS.sub("", text.lower())
    text = re.sub("[أإآٱ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


def tokenize(text):
    return re.findall(r"[^\W\d_]+", normalize(text))


STOP = {
    "en": set(tokenize(" ".join(stopwords.words("english")))),
    "ar": set(tokenize(" ".join(stopwords.words("arabic")))),
}


@lru_cache(maxsize=None)
def stem(word, lang):
    if lang == "en":
        return porter.stem(word)
    return re.sub(r"^(وال|بال|كال|فال|لل|ال)(?=\w{3,})", "", word)


def preprocess(text, lang):
    """Used for the passages now and for the user's queries later."""
    return [stem(w, lang) for w in tokenize(text) if w not in STOP[lang]]


def main():
    n = 0
    with open("data/passages.jsonl", encoding="utf-8") as f, \
         open("data/tokens.jsonl", "w", encoding="utf-8") as out:
        for line in f:
            p = json.loads(line)
            row = {"id": p["id"], "lang": p["lang"],
                   "tokens": preprocess(p["text"], p["lang"])}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print("Processed:", n)
    print(preprocess("The pillars of fasting", "en"))
    print(preprocess("أَرْكَانُ الصِّيَامِ", "ar"))


if __name__ == "__main__":
    main()
