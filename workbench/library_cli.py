"""Document library commands.

From the project folder:
    uv run python -m workbench.library_cli ingest          # index everything in data/library/
    uv run python -m workbench.library_cli refresh         # re-apply catalog.csv without re-indexing
    uv run python -m workbench.library_cli search "how are senators elected?"   # no AI, no cost
    uv run python -m workbench.library_cli ask "how are senators elected?" --country PH
    uv run python -m workbench.library_cli eval            # score search on config/golden_questions.csv
    uv run python -m workbench.library_cli eval --with-answers   # also check the AI answers (costs tokens)

`ask` needs ANTHROPIC_API_KEY, or a local model:
    export WORKBENCH_MODEL=ollama:qwen3.5:9b    # free, runs on the Mac (see the README)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

from workbench.answer import DEFAULT_MODEL, ask, model_problem
from workbench.library import (CHUNKER_VERSIONS, DEFAULT_CHUNKER, DEFAULT_EMBEDDINGS, INDEX_DIR,
                                LIBRARY_DIR, ROOT, Library, read_catalog)

GOLDEN = ROOT / "config" / "golden_questions.csv"


def _filters(args) -> dict:
    return {"country": args.country, "doc_type": args.doc_type,
            "year_from": args.year_from, "year_to": args.year_to}


def _add_filters(parser) -> None:
    parser.add_argument("--country", help="e.g. PH or PK")
    parser.add_argument("--doc-type", help="as written in catalog.csv, e.g. law, methodology")
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("-k", type=int, default=6, help="excerpts to retrieve (default 6)")


def cmd_ingest(library: Library, args) -> int:
    report = library.ingest(args.library_dir)
    if not report.rows:
        print(f"No files in {args.library_dir}. Add PDF, MD or TXT files and run again.")
        return 0
    for row in report.rows:
        note = f"  ({row['note']})" if row["note"] else ""
        print(f"  {row['status']:<9} {row['chunks']:>5} chunks  {row['file']}{note}")
    print(f"\nIndex holds {library.count():,} chunks.")
    catalog = read_catalog(args.library_dir)
    present = {p.name for p in args.library_dir.iterdir() if p.is_file()}
    blank = sorted(name for name, row in catalog.items()
                   if name in present and not (row.get("country", "").strip() and row.get("year", "").strip()))
    if blank:
        print(f"These files have no country or year in catalog.csv yet: {', '.join(blank)}. "
              "Fill them in, then run `refresh` so the filters work.")
    return 0


def cmd_search(library: Library, args) -> int:
    hits = library.search(args.question, k=args.k, **_filters(args))
    if not hits:
        print("No documents match these filters.")
        return 0
    for hit in hits:
        meta = hit.metadata
        print(f"[{hit.rank}] {hit.label()}  | {meta.get('file')} | {meta.get('country') or '-'} "
              f"{meta.get('year') or '-'} | vector {hit.vector_score} keyword {hit.keyword_score}")
        print(textwrap.indent(textwrap.shorten(hit.text, 400), "    "))
    return 0


def _model_ready() -> bool:
    problem = model_problem(os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL))
    if problem:
        print(problem, file=sys.stderr)
    return problem is None


def cmd_ask(library: Library, args) -> int:
    answer = ask(library, args.question, k=args.k, **_filters(args))
    print(answer.render())
    return 0


def _squash(text: str | None) -> str:
    """Lowercase and collapse whitespace, so a phrase matches across line breaks."""
    return " ".join((text or "").lower().split())


def _int(value: str) -> int | None:
    return int(value) if value and value.strip().isdigit() else None


def cmd_eval(library: Library, args) -> int:
    if not args.golden.exists():
        print(f"{args.golden} is missing.")
        return 2
    with open(args.golden, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("question", "").strip()]
    if not rows:
        print(f"No questions yet. Add rows to {args.golden.name}: real questions the team "
              "asks, the file that answers each, and whether the library should find it.")
        return 0

    found_rows, rr_total, hits_total, answer_ok = 0, 0.0, 0, 0
    for row in rows:
        filters = {"country": row.get("country") or None, "doc_type": None,
                   "year_from": _int(row.get("year_from", "")), "year_to": _int(row.get("year_to", ""))}
        should_find = row.get("should_find", "yes").strip().lower() != "no"
        line = f"- {row['question'][:70]:<70}"
        if should_find and row.get("expected_file"):
            found_rows += 1
            page = _int(row.get("expected_page", ""))
            phrase = _squash(row.get("expected_phrase", ""))
            hits = library.search(row["question"], k=args.k, **filters)
            rank = next((h.rank for h in hits if h.metadata.get("file") == row["expected_file"]
                         and (page is None or h.metadata.get("page") == page)
                         and (not phrase or phrase in _squash(h.text))), None)
            if rank:
                hits_total += 1
                rr_total += 1 / rank
            line += f"  search: {'rank ' + str(rank) if rank else 'MISSED'}"
        if args.with_answers:
            answer = ask(library, row["question"], k=args.k, **filters)
            cited_files = {s["file"] for s in answer.sources}
            ok = (answer.status == "answered" and row.get("expected_file", "") in cited_files) \
                if should_find else answer.status in ("not_found", "no_documents")
            answer_ok += ok
            line += f"  answer: {answer.status}{'' if ok else '  <-- check'}"
        print(line)

    if found_rows:
        print(f"\nSearch: answer passage in top {args.k} for {hits_total}/{found_rows} "
              f"({100 * hits_total / found_rows:.0f}%), MRR {rr_total / found_rows:.2f}")
    if args.with_answers:
        print(f"Answers as expected: {answer_ok}/{len(rows)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library-dir", type=Path, default=LIBRARY_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--embeddings", default=os.environ.get("WORKBENCH_EMBEDDINGS", DEFAULT_EMBEDDINGS))
    parser.add_argument("--chunker", choices=sorted(CHUNKER_VERSIONS),
                        default=os.environ.get("WORKBENCH_CHUNKER", DEFAULT_CHUNKER),
                        help="how ingest splits files (default: headings)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest")
    sub.add_parser("refresh")
    p = sub.add_parser("search"); p.add_argument("question"); _add_filters(p)
    p = sub.add_parser("ask"); p.add_argument("question"); _add_filters(p)
    p = sub.add_parser("eval"); p.add_argument("-k", type=int, default=6)
    p.add_argument("--golden", type=Path, default=GOLDEN)
    p.add_argument("--with-answers", action="store_true")
    args = parser.parse_args(argv)

    needs_model = args.command == "ask" or (args.command == "eval" and args.with_answers)
    if needs_model and not _model_ready():  # check before the slower library load
        return 2
    library = Library(args.index_dir, args.embeddings, args.chunker)
    if args.command == "ingest":
        return cmd_ingest(library, args)
    if args.command == "refresh":
        print(f"Updated metadata on {library.refresh_metadata(args.library_dir):,} chunks.")
        return 0
    if args.command == "search":
        return cmd_search(library, args)
    if args.command == "ask":
        return cmd_ask(library, args)
    return cmd_eval(library, args)


if __name__ == "__main__":
    raise SystemExit(main())
