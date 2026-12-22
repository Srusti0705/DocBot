import tempfile
import unittest

from docbot.chunking import chunk_pages
from docbot.embedders import TfidfEmbedder
from docbot.index import Index
from docbot.loader import load_pages
from tests.helpers import CHUNK, SAMPLE, FakeEmbedder

CHUNKS = chunk_pages(load_pages(SAMPLE), "handbook.pdf", **CHUNK)


class IndexTests(unittest.TestCase):
    def test_search_finds_the_right_page(self):
        top = Index(TfidfEmbedder(), CHUNKS).search("How many days to return a product?", 1)[0]
        self.assertEqual(top["chunk"]["page"], 1)
        self.assertIn("30 days", top["chunk"]["text"])

    def test_results_are_sorted_and_limited(self):
        hits = Index(TfidfEmbedder(), CHUNKS).search("warranty", 3)
        self.assertEqual(len(hits), 3)
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_index_rejected(self):
        with self.assertRaises(ValueError):
            Index(TfidfEmbedder(), [])

    def test_save_and_load_tfidf(self):
        with tempfile.TemporaryDirectory() as folder:
            Index(TfidfEmbedder(), CHUNKS).save(folder)
            loaded = Index.load(folder, TfidfEmbedder())
            self.assertEqual(len(loaded.chunks), len(CHUNKS))
            self.assertEqual(loaded.search("express shipping cost", 1)[0]["chunk"]["page"], 3)

    def test_saved_matrix_is_reused_for_api_embedders(self):
        with tempfile.TemporaryDirectory() as folder:
            original = Index(FakeEmbedder(), CHUNKS)
            original.save(folder)
            loaded = Index.load(folder, FakeEmbedder())
            self.assertTrue((loaded.matrix == original.matrix).all())

    def test_loading_with_a_different_embedder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Index(TfidfEmbedder(), CHUNKS).save(folder)
            with self.assertRaises(ValueError):
                Index.load(folder, FakeEmbedder())


if __name__ == "__main__":
    unittest.main()
