"""'Ask FinPath': TF-IDF retrieval over glossary.json, optional LLM answer grounded in it."""
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .llm_explainer import _generate, check_numbers

MIN_SCORE = 0.05


def load_glossary(path):
    """glossary.json: {concept: {meaning, example, now}}"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_index(glossary):
    keys = list(glossary)
    docs = [f"{k.replace('_', ' ')} {v.get('meaning', '')} {v.get('example', '')}" for k, v in glossary.items()]
    vec = TfidfVectorizer(stop_words="english").fit(docs)
    return {"keys": keys, "vec": vec, "mat": vec.transform(docs), "glossary": glossary}


def retrieve(index, question, k=2):
    """Top-k glossary entries as [(concept, entry, score)]; empty if nothing relevant."""
    sims = cosine_similarity(index["vec"].transform([question]), index["mat"])[0]
    order = sims.argsort()[::-1][:k]
    return [(index["keys"][i], index["glossary"][index["keys"][i]], float(sims[i]))
            for i in order if sims[i] >= MIN_SCORE]


def answer(question, index, facts=None, llm=None):
    """Returns (text, source). Refuses when the glossary does not cover the question."""
    hits = retrieve(index, question)
    if not hits:
        return "Sorry, I can only explain the money concepts in my glossary. Try rephrasing your question.", "refused"
    entries = {c: e for c, e, _ in hits}
    base = "\n\n".join(f"{c.replace('_', ' ').title()}: {e.get('meaning', '')} Example: {e.get('example', '')}"
                       for c, e in entries.items())
    if llm is None:
        return base, "template"
    ctx = {"entries": entries, "your_numbers": facts or {}}
    system = ("Answer the beginner's question using ONLY the entries given. If they do not cover it, say "
              "you don't know. Use only numbers from the JSON. Maximum 100 words.")
    txt = _generate(llm, system, f"Question: {question}\nJSON: {json.dumps(ctx)}", max_new_tokens=200)
    ok, _ = check_numbers(txt, ctx)
    return (txt, "llm") if ok else (base, "llm-rejected")
