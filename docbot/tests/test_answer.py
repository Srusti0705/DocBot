import unittest

from docbot.answer import NOT_FOUND, ask, build_prompt
from docbot.chunking import chunk_pages
from docbot.embedders import TfidfEmbedder
from docbot.index import Index
from docbot.loader import load_pages
from tests.helpers import CHUNK, SAMPLE

INDEX = Index(TfidfEmbedder(), chunk_pages(load_pages(SAMPLE), "handbook.pdf", **CHUNK))


class AskTests(unittest.TestCase):
    def test_prompt_contains_only_retrieved_context_and_the_rules(self):
        seen = {}

        def llm(prompt):
            seen["prompt"] = prompt
            return "Refunds take 5 to 7 days [S1]."

        result = ask("How many days do I have to return a product?", INDEX, llm, k=1)
        self.assertIn("30 days", seen["prompt"])
        self.assertNotIn("Monday to Saturday", seen["prompt"])        # unrelated page not sent
        self.assertIn("ONLY the context", seen["prompt"])
        self.assertFalse(result["abstained"])

    def test_citations_point_to_file_and_page(self):
        result = ask("How many days do I have to return a product?", INDEX, lambda p: "30 days [S1]", k=1)
        self.assertIn("[handbook.pdf p.1]", result["answer"])
        self.assertEqual(result["sources"][0]["page"], 1)

    def test_abstains_without_calling_the_llm(self):
        def llm(prompt):
            raise AssertionError("the LLM must not be called when nothing relevant was found")

        result = ask("Who is the CEO of the company?", INDEX, llm, min_score=0.1)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["answer"], NOT_FOUND)
        self.assertEqual(result["sources"], [])

    def test_prompt_numbers_every_source(self):
        hits = INDEX.search("warranty", 2)
        prompt = build_prompt("q?", hits)
        self.assertIn("[S1] (handbook.pdf, page", prompt)
        self.assertIn("[S2]", prompt)


if __name__ == "__main__":
    unittest.main()
