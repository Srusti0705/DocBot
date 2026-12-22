"""Step 3: turn text into vectors so similar meanings can be found with maths.

Two interchangeable backends:
  embed_documents(list_of_text) -> 2D array (one row per chunk)
  embed_query(text)             -> 1D array
All vectors are length-normalised, so a dot product is the cosine similarity.
"""
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class TfidfEmbedder:
    """Offline backend, no API key. Matches shared words, not meaning."""
    name = "tfidf"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

    def embed_documents(self, texts):
        return _normalise(self.vectorizer.fit_transform(texts).toarray())

    def embed_query(self, text):
        return _normalise(self.vectorizer.transform([text]).toarray())[0]


class GeminiEmbedder:
    """Semantic backend using Gemini embeddings (needs GEMINI_API_KEY)."""
    name = "gemini"

    def __init__(self, model=None, batch_size=50):
        from google import genai                      # imported here so tests run without the SDK
        self.client = genai.Client()
        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.batch_size = batch_size

    def _embed(self, texts, task_type):
        from google.genai import types
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            result = self.client.models.embed_content(
                model=self.model, contents=texts[i:i + self.batch_size],
                config=types.EmbedContentConfig(task_type=task_type))
            vectors.extend(e.values for e in result.embeddings)
        return _normalise(np.array(vectors, dtype=float))

    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def make_embedder(name: str):
    if name == "gemini":
        return GeminiEmbedder()
    if name == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"unknown embedder {name!r}")
