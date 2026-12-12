"""Command line: ``contextual-rag index|search|ask``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .llm import ClaudeLLM
from .pipeline import ContextualRAG
from .query import HyDE, MultiQuery
from .retrieval import get_embedder

SUFFIXES = {".md", ".markdown", ".txt", ".rst"}


def _files(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for path in map(Path, paths):
        found += sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return [p for p in found if p.suffix.lower() in SUFFIXES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="contextual-rag",
        description="Contextual Retrieval RAG: Claude-contextualized chunks + BM25/vector hybrid search.",
    )
    parser.add_argument("--index-dir", default=".contextual-rag", help="index location")
    parser.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="index .md/.txt/.rst files or folders")
    index.add_argument("paths", nargs="+")
    index.add_argument("--no-context", action="store_true", help="skip Claude chunk context")
    index.add_argument("--embedder", default="hashing", help="embedder spec (default: hashing)")
    for name in ("search", "ask"):
        cmd = sub.add_parser(name, help=f"{name} the index")
        cmd.add_argument("query")
        cmd.add_argument("-k", type=int, default=5, help="chunks to retrieve")
        cmd.add_argument("--expand", choices=["multi", "hyde"], help="LLM query expansion")
    args = parser.parse_args(argv)
    llm = ClaudeLLM(args.model) if args.model else None

    if args.command == "index":
        files = _files(args.paths)
        rag = ContextualRAG(llm, get_embedder(args.embedder), contextual=not args.no_context)
        chunks = sum(rag.add_document(str(f), f.read_text(encoding="utf-8")) for f in files)
        rag.save(args.index_dir)
        print(f"indexed {len(files)} files as {chunks} chunks -> {args.index_dir}")
        return 0

    rag = ContextualRAG.load(args.index_dir, llm)

    if args.expand:
        rag.query_transform = (MultiQuery if args.expand == "multi" else HyDE)(rag.llm)
    if args.command == "search":
        for n, hit in enumerate(rag.search(args.query, args.k), 1):
            ranks = f"bm25 #{hit.bm25_rank or '-'}, dense #{hit.dense_rank or '-'}"
            print(f"[{n}] {hit.score:.4f}  {hit.chunk.id}  ({ranks})\n    {hit.chunk.text[:160]}")
        return 0
    answer = rag.ask(args.query, args.k)
    print(answer.text + "\n\nSources:")
    for n, hit in enumerate(answer.sources, 1):
        print(f"  [{n}] {hit.chunk.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
