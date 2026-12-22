"""Command line:  python -m docbot {ask,index,serve,eval} ...   (see README)"""
import argparse
import sys
from pathlib import Path

from docbot.answer import GeminiGenerator, ask
from docbot.chunking import chunk_pages
from docbot.embedders import make_embedder
from docbot.evaluate import evaluate
from docbot.index import Index
from docbot.loader import load_pages

# Similarity scores are not comparable across embedders. TF-IDF default was set on the sample
# handbook (see README); Gemini is off until you tune it with `docbot eval`.
DEFAULT_MIN_SCORE = {"tfidf": 0.10, "gemini": 0.0}


def build_index(args) -> Index:
    embedder = make_embedder(args.embedder)
    if getattr(args, "index_dir", None) and (Path(args.index_dir) / "meta.json").exists():
        return Index.load(args.index_dir, embedder)
    chunks = chunk_pages(load_pages(args.file), Path(args.file).name, args.chunk_size, args.overlap)
    index = Index(embedder, chunks)
    if getattr(args, "index_dir", None):
        index.save(args.index_dir)
    return index


def min_score_for(args) -> float:
    return args.min_score if args.min_score is not None else DEFAULT_MIN_SCORE[args.embedder]


def show(result, no_llm=False):
    if no_llm:
        return
    print("\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  - {s['source']} page {s['page']} (score {s['score']}): {s['excerpt']}...")


def cmd_ask(args):
    index = build_index(args)
    print(f"Indexed {len(index.chunks)} chunks ({args.embedder}).")
    generator = None if args.no_llm else GeminiGenerator()
    min_score = min_score_for(args)

    def one(q):
        if args.no_llm:                                    # retrieval only: shows what the LLM WOULD see
            for h in index.search(q, args.k):
                c = h["chunk"]
                print(f"\n[page {c['page']}, score {h['score']:.3f}] {c['text']}")
            return
        show(ask(q, index, generator, args.k, min_score))

    if args.question:
        one(args.question)
    else:
        while (q := input("\nQuestion> ").strip()):
            one(q)


def cmd_index(args):
    build_index(args)
    print(f"Index saved to {args.index_dir}")


def cmd_serve(args):
    import uvicorn
    from docbot.api import create_app
    index = build_index(args)
    uvicorn.run(create_app(index, GeminiGenerator(), min_score_for(args)), host=args.host, port=args.port)


def cmd_eval(args):
    index = build_index(args)
    result = evaluate(index, args.labels, args.k, min_score_for(args))
    for key, value in result.items():
        print(f"{key}: {round(value, 3) if isinstance(value, float) else value}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="docbot", description="Ask questions about a document using RAG")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, question=False):
        p.add_argument("file", help="PDF or .txt file")
        p.add_argument("--embedder", choices=["tfidf", "gemini"], default="gemini")
        p.add_argument("--index-dir", help="save/load the index here so the document is embedded only once")
        p.add_argument("--chunk-size", type=int, default=700)
        p.add_argument("--overlap", type=int, default=120)
        p.add_argument("--k", type=int, default=3, help="chunks to retrieve")
        p.add_argument("--min-score", type=float, default=None, help="refuse to answer below this similarity")
        if question:
            p.add_argument("question", nargs="?", help="omit for interactive mode")
            p.add_argument("--no-llm", action="store_true", help="only show retrieved chunks (no API call for the answer)")

    p = sub.add_parser("ask"); common(p, question=True); p.set_defaults(func=cmd_ask)
    p = sub.add_parser("index"); common(p); p.set_defaults(func=cmd_index)
    p = sub.add_parser("serve"); common(p)
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("eval"); common(p)
    p.add_argument("--labels", required=True)
    p.set_defaults(func=cmd_eval)

    args = ap.parse_args(argv)
    if args.command == "index" and not args.index_dir:
        sys.exit("--index-dir is required for the index command")
    args.func(args)
