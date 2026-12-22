"""Step 4: the searchable index of chunks. Can be saved to disk so a big PDF is embedded only once."""
import json
from pathlib import Path

import numpy as np


class Index:
    def __init__(self, embedder, chunks, matrix=None):
        if not chunks:
            raise ValueError("no chunks to index")
        self.embedder = embedder
        self.chunks = chunks
        self.matrix = matrix if matrix is not None else embedder.embed_documents([c["text"] for c in chunks])

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Returns up to k hits, best first: {"chunk": {...}, "score": float}."""
        scores = self.matrix @ self.embedder.embed_query(query)      # cosine similarity
        best = np.argsort(scores)[::-1][:k]
        return [{"chunk": self.chunks[int(i)], "score": float(scores[i])} for i in best]

    # ---------- persistence ----------
    def save(self, folder: str):
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({"embedder": self.embedder.name}), encoding="utf-8")
        if self.embedder.name != "tfidf":        # TF-IDF is cheap to rebuild; API embeddings are not
            np.save(out / "matrix.npy", self.matrix)

    @classmethod
    def load(cls, folder: str, embedder):
        src = Path(folder)
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise ValueError(f"index was built with {meta['embedder']!r} but {embedder.name!r} was requested")
        chunks = json.loads((src / "chunks.json").read_text(encoding="utf-8"))
        matrix = np.load(src / "matrix.npy") if (src / "matrix.npy").exists() else None
        return cls(embedder, chunks, matrix)
