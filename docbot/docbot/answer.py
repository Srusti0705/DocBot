"""Step 5: answer using ONLY the retrieved chunks, or admit the document does not say."""
import os

NOT_FOUND = "I could not find that in the document."

PROMPT = """You are a careful assistant answering questions about a document.
Use ONLY the context below. If the answer is not in the context, reply exactly:
"I could not find that in the document." Do not guess and do not add outside facts.
Cite the sources you used like [S1].

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: list[dict]) -> str:
    lines = [f"[S{i}] ({h['chunk']['source']}, page {h['chunk']['page']}) {h['chunk']['text']}"
             for i, h in enumerate(hits, 1)]
    return PROMPT.format(context="\n\n".join(lines), question=question)


class GeminiGenerator:
    def __init__(self, model=None):
        from google import genai
        self.client = genai.Client()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def __call__(self, prompt: str) -> str:
        return self.client.models.generate_content(model=self.model, contents=prompt).text


def _sources(hits):
    return [{"source": h["chunk"]["source"], "page": h["chunk"]["page"], "chunk": h["chunk"]["id"],
             "score": round(h["score"], 3), "excerpt": h["chunk"]["text"][:160]} for h in hits]


def ask(question: str, index, generator, k: int = 3, min_score: float = 0.0) -> dict:
    """If even the best chunk scores below min_score, skip the LLM and say so: cheaper and no made-up answer."""
    hits = index.search(question, k)
    if hits[0]["score"] < min_score:
        return {"answer": NOT_FOUND, "abstained": True, "best_score": round(hits[0]["score"], 3), "sources": []}
    text = generator(build_prompt(question, hits))
    for i, h in enumerate(hits, 1):               # make [S1] mean something to the reader
        text = text.replace(f"[S{i}]", f"[{h['chunk']['source']} p.{h['chunk']['page']}]")
    return {"answer": text, "abstained": False, "best_score": round(hits[0]["score"], 3), "sources": _sources(hits)}
