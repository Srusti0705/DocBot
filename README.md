# DocBot: ask questions about a PDF (RAG with page citations)

DocBot answers questions about a document using **retrieval-augmented generation (RAG)**. Instead of sending a whole PDF to an LLM, it finds the few passages that matter, sends only those, and cites the page each answer came from. If the document does not contain the answer, it says so instead of guessing.

## How it works

```
PDF --> pages --> overlapping chunks (each keeps its page number)
                        |
                  embeddings (Gemini, or offline TF-IDF)  --> index (saved to disk)
                                                                  |
question --> embedding --> top-k most similar chunks (cosine) ----+
                                   |
        best score too low?  -->  "I could not find that in the document."  (LLM is NOT called)
                                   |
        otherwise: prompt = rules + retrieved chunks + question --> Gemini --> answer + [file p.N] citations
```

| Module | Role |
|---|---|
| `docbot/loader.py` | reads a PDF or .txt page by page |
| `docbot/chunking.py` | overlapping chunks that never cross a page, so page citations are exact |
| `docbot/embedders.py` | `GeminiEmbedder` (semantic) and `TfidfEmbedder` (offline, keyword-based) behind one interface |
| `docbot/index.py` | cosine-similarity search; saves and loads the index so a document is embedded only once |
| `docbot/answer.py` | grounded prompt, "refuse if nothing relevant" rule, citation formatting |
| `docbot/api.py` | FastAPI app: `GET /health`, `POST /ask` |
| `docbot/evaluate.py` | measures retrieval hit rate and refusal accuracy on labelled questions |
| `docbot/cli.py` | `ask`, `index`, `serve`, `eval` commands |

## Install

```bash
git clone <your-repo-url> && cd docbot
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Use it

**Without an API key** (shows which passages would be sent to the LLM):

```bash
python -m docbot ask sample/handbook.pdf "How much does express shipping cost?" \
    --embedder tfidf --no-llm --chunk-size 250 --overlap 40
```

**With Gemini** (free key from Google AI Studio):

```bash
export GEMINI_API_KEY="your-key"                        # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
python -m docbot ask your_file.pdf "What does the termination clause say?"
python -m docbot ask your_file.pdf                      # interactive mode

python -m docbot index your_file.pdf --index-dir .docbot_index        # embed once...
python -m docbot ask your_file.pdf "..." --index-dir .docbot_index    # ...reuse many times

python -m docbot serve your_file.pdf                    # REST API on http://127.0.0.1:8000/docs
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "How long is the warranty?", "k": 3}'
```

Models default to `gemini-embedding-001` and `gemini-2.5-flash`. If Google retires a model, set `GEMINI_EMBED_MODEL` or `GEMINI_MODEL`.

## Measuring quality

Rather than judging answers by eye, `docbot eval` scores retrieval on labelled questions (`sample/eval.json`):

```bash
python -m docbot eval sample/handbook.pdf --embedder tfidf --labels sample/eval.json --chunk-size 250 --overlap 40
```

Result on the 10-question sample handbook with offline TF-IDF retrieval:

| Metric | Value |
|---|---|
| hit@1 and hit@3 (right page and passage retrieved) | 1.0 (7 of 7 answerable questions) |
| false refusals (answerable question wrongly refused) | 0.0 |
| refusal accuracy (unanswerable question correctly refused) | 0.67 (2 of 3) |

The one miss is instructive: *"Which programming languages does the mobile app support?"* is not in the handbook, but it shares the word "support" with it, and keyword matching cannot tell the difference. Semantic embeddings (`--embedder gemini`) should handle this better. The Gemini path has not been measured, so run `docbot eval --embedder gemini` and set `--min-score` from the results. The sample is small and hand-written, so treat these numbers as a demonstration of the method, not a benchmark.

## Tests

```bash
python -m unittest -v        # 27 tests, offline, no API key
```

They cover chunking (size, overlap, no mid-word cuts, page boundaries), loading, the index (search, ordering, save and load, mismatched embedder), answering (the LLM sees only relevant chunks, citations map to pages, it refuses without calling the LLM), the API (including input validation) and the evaluation. A GitHub Actions workflow runs them on Python 3.10 to 3.12.

## Limits

Scanned PDFs need OCR first. Tables and multi-column layouts may extract in a jumbled order. The index is a NumPy matrix searched exhaustively, which is fine for hundreds of pages; a vector database would be the next step for much larger collections.

## Ideas to extend it

Hybrid keyword and semantic retrieval, a re-ranking step, multiple documents in one index, streaming answers, a small web UI, or an LLM-as-judge to score answer quality as well as retrieval.

## License

MIT
