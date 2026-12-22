"""Step 2: split pages into overlapping chunks that remember their page."""
from docbot.loader import Page


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                                   # cut at a space, not mid-word
            space = text.rfind(" ", start + size // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        if nxt < len(text) and text[nxt - 1] != " ":          # start the next chunk at a word boundary
            space = text.find(" ", nxt)
            nxt = space + 1 if space != -1 else len(text)
        start = nxt
    return [c for c in chunks if c]


def chunk_pages(pages: list[Page], source: str, size: int = 700, overlap: int = 120) -> list[dict]:
    """Chunks never cross a page boundary, so the page number in a citation is always exact."""
    chunks = []
    for page in pages:
        for text in chunk_text(page.text, size, overlap):
            chunks.append({"id": len(chunks), "source": source, "page": page.number, "text": text})
    return chunks
