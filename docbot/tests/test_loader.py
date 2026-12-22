import os
import tempfile
import unittest

from docbot.loader import load_pages
from tests.helpers import SAMPLE


class LoaderTests(unittest.TestCase):
    def test_pdf_pages_are_numbered(self):
        pages = load_pages(SAMPLE)
        self.assertEqual([p.number for p in pages], [1, 2, 3])
        self.assertIn("30 days", pages[0].text)
        self.assertIn("12 month", pages[1].text)

    def test_text_file_is_one_page(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("some text")
        try:
            self.assertEqual(len(load_pages(f.name)), 1)
        finally:
            os.remove(f.name)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_pages("no/such/file.pdf")

    def test_empty_document_is_rejected(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("   \n ")
        try:
            with self.assertRaises(ValueError):
                load_pages(f.name)
        finally:
            os.remove(f.name)


if __name__ == "__main__":
    unittest.main()
