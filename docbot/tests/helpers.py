import numpy as np

SAMPLE = "sample/handbook.pdf"
LABELS = "sample/eval.json"
CHUNK = dict(size=250, overlap=40)


class FakeEmbedder:
    """Letter-frequency 'embeddings': deterministic, offline, good enough to test the plumbing."""
    name = "fake"

    @staticmethod
    def _vec(text):
        v = np.zeros(26)
        for ch in text.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.array([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)
