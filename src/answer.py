"""RAG answer step: hybrid retrieval, then Gemini writes a cited answer."""
import os
import re
import time

from google import genai
from google.genai import types

from search import DOCS
from semantic import hybrid

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # copy a model name from AI Studio
TOP_K = 8
MAX_CHARS = 1500  # long hadiths are cut so the prompt stays small

SYSTEM = """You are an assistant for questions about Islamic sources.
Rules:
1. Answer ONLY from the numbered passages given in the user message. Never use your own memory.
2. After every claim write the passage number in square brackets, for example [2].
3. If the question asks for a personal ruling (fatwa) about the user's own situation, for example "is MY fast valid", start with one sentence saying you cannot give a personal ruling and that a qualified scholar should be asked. Then, only if some passages are really relevant, summarise them with citations. Do not decide the case.
4. If the passages do not contain the answer, reply exactly: "I could not find this in my sources." (in the user's language). Add the sentence about a scholar only if rule 3 applies.
5. Reply in the language of the question. Keep the answer short (3 to 6 sentences).
6. Quote a passage only when needed, and keep quotes short.
7. Use a passage only if it directly answers the question. Do not join passages that merely contain the same keyword as the question.
8. Do not turn a statement made in a specific context (a debate, one person, one event, a pre-Islamic custom) into a general rule. Mention the context briefly, or leave the passage out.
9. For a broad question such as a definition, if no passage gives a direct answer, say so in one sentence, then briefly say what the closest passages are about, with their context."""


def build_prompt(question, passages):
    blocks = [f"[{n}] ({DOCS[d]['source']})\n{DOCS[d]['text'][:MAX_CHARS]}"
              for n, d in enumerate(passages, start=1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def ask(question):
    """Returns (answer text, list of (number, passage id, source))."""
    passages = [d for d, _ in hybrid(question, top=TOP_K, same_language=False)]
    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2)
    delays = [10, 20, 40, 60]  # seconds to wait before each retry
    for attempt in range(len(delays) + 1):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=build_prompt(question, passages), config=config)
            break
        except Exception as error:
            busy = any(code in str(error) for code in ("429", "500", "503"))
            if not busy or attempt == len(delays):
                raise
            print(f"  (Gemini is busy, retrying in {delays[attempt]} s...)")
            time.sleep(delays[attempt])
    sources = [(n, d, DOCS[d]["source"]) for n, d in enumerate(passages, start=1)]
    return response.text, sources


def main():
    print("Ask a question in English or Arabic. Empty line to quit.")
    while question := input("\nQuestion> ").strip():
        try:
            answer, sources = ask(question)
        except Exception as error:
            print("\nGemini did not answer:", str(error)[:200])
            print("Wait a minute and ask again, or set another model with GEMINI_MODEL.")
            continue
        # handles [1], [1], [2] and also [1, 2, 3]
        cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
                 for n in re.findall(r"\d+", group)}
        print("\n" + answer + "\n\nSources:")
        for n, doc_id, source in sources:
            if n in cited:
                print(f"  [{n}] {source}  ({doc_id})")
        if not cited:
            print("  (no passage was used)")


if __name__ == "__main__":
    main()
