import contextlib
import io
import unittest

from docbot.chunking import chunk_pages
from docbot.cli import main
from docbot.embedders import TfidfEmbedder
from docbot.evaluate import evaluate
from docbot.index import Index
from docbot.loader import load_pages
from tests.helpers import CHUNK, LABELS, SAMPLE


class EvaluationTests(unittest.TestCase):
    def test_retrieval_quality_on_the_sample_handbook(self):
        index = Index(TfidfEmbedder(), chunk_pages(load_pages(SAMPLE), "handbook.pdf", **CHUNK))
        result = evaluate(index, LABELS, k=3, min_score=0.10)
        self.assertEqual(result["answerable"], 7)
        self.assertEqual(result["hit@1"], 1.0)
        self.assertEqual(result["false_abstain_rate"], 0.0)
        # Known limit, documented in the README: keyword matching cannot refuse a question that
        # shares a word ("support") with the document, so 2 of 3 unanswerable questions are caught.
        self.assertGreaterEqual(result["abstain_accuracy"], 2 / 3 - 1e-9)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(list(argv))
        return out.getvalue()

    def test_ask_no_llm_shows_retrieved_chunks_with_pages(self):
        text = self.run_cli("ask", SAMPLE, "How many days to return a product?", "--embedder", "tfidf",
                            "--no-llm", "--chunk-size", "250", "--overlap", "40")
        self.assertIn("page 1", text)
        self.assertIn("30 days", text)

    def test_eval_command(self):
        text = self.run_cli("eval", SAMPLE, "--embedder", "tfidf", "--labels", LABELS,
                            "--chunk-size", "250", "--overlap", "40")
        self.assertIn("hit@1: 1.0", text)


if __name__ == "__main__":
    unittest.main()
