import unittest

from fastapi.testclient import TestClient

from docbot.api import create_app
from docbot.chunking import chunk_pages
from docbot.embedders import TfidfEmbedder
from docbot.index import Index
from docbot.loader import load_pages
from tests.helpers import CHUNK, SAMPLE

INDEX = Index(TfidfEmbedder(), chunk_pages(load_pages(SAMPLE), "handbook.pdf", **CHUNK))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(INDEX, lambda prompt: "stub answer [S1]", min_score=0.1))

    def test_health(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["embedder"], "tfidf")

    def test_ask_returns_answer_and_sources(self):
        res = self.client.post("/ask", json={"question": "How much does express shipping cost?", "k": 2})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertFalse(body["abstained"])
        self.assertEqual(body["sources"][0]["page"], 3)
        self.assertIn("p.3", body["answer"])

    def test_unrelated_question_abstains(self):
        body = self.client.post("/ask", json={"question": "What is the weather in Bengaluru today?"}).json()
        self.assertTrue(body["abstained"])

    def test_input_is_validated(self):
        self.assertEqual(self.client.post("/ask", json={"question": "hi"}).status_code, 422)
        self.assertEqual(self.client.post("/ask", json={"question": "valid question", "k": 99}).status_code, 422)
        self.assertEqual(self.client.post("/ask", json={}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
