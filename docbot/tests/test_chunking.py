import unittest

from docbot.chunking import chunk_pages, chunk_text
from docbot.loader import Page


class ChunkTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("hello world", 100, 10), ["hello world"])

    def test_size_limit_coverage_and_overlap(self):
        text = " ".join(f"w{i}" for i in range(300))
        chunks = chunk_text(text, 200, 40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        for i in range(300):
            self.assertTrue(any(f"w{i}" in c.split() for c in chunks), f"w{i} lost")
        self.assertTrue(set(chunks[0].split()) & set(chunks[1].split()))

    def test_never_splits_a_word(self):
        for c in chunk_text(" ".join(["internationalisation"] * 40), 100, 10):
            self.assertTrue(all(w == "internationalisation" for w in c.split()))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            chunk_text("abc", 10, 10)

    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])


class ChunkPagesTests(unittest.TestCase):
    def test_chunks_keep_their_page_and_never_cross_pages(self):
        pages = [Page(1, "alpha " * 100), Page(2, "beta " * 100)]
        chunks = chunk_pages(pages, "doc.pdf", 120, 20)
        self.assertEqual({c["page"] for c in chunks}, {1, 2})
        for c in chunks:
            words = set(c["text"].split())
            self.assertEqual(words, {"alpha"} if c["page"] == 1 else {"beta"})
        self.assertEqual([c["id"] for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(c["source"] == "doc.pdf" for c in chunks))


if __name__ == "__main__":
    unittest.main()
