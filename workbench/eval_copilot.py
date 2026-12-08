"""Score the copilot on a fixed set of questions with known answers.

Each question in config/copilot_eval.csv says what a good answer looks like:
    expect_status   answered, not_found or clarify (several allowed, joined by |)
    expect_tools    tools that must be called, joined by ; (a|b means either will do)
    expect_numbers  numbers the answer must contain, joined by ; (commas optional); a|b means either
    expect_all      phrases that must all appear, joined by ;
    expect_any      phrases of which at least one must appear, joined by |
    expect_source   text that must appear in at least one cited source's label
    forbid          a phrase that must not appear
Every answer must also pass the copilot's own checks: no unknown keys, no unverified
numbers and no quotes missing from their passage.

Run from the project folder:
    uv run python -m workbench.eval_copilot                      # every question once
    uv run python -m workbench.eval_copilot --runs 3 --pause 5   # three times, slower pace
    uv run python -m workbench.eval_copilot --ids r_pres22,d_first_test

Each question costs a few model calls, so the full set once is about 100 requests.
Results go to data/logs/eval_<time>.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from workbench.copilot import CopilotAnswer, _numbers, is_quota_error
from workbench.library import ROOT

EVAL_PATH = ROOT / "config" / "copilot_eval.csv"
OUT_DIR = ROOT / "data" / "logs"
CALLS_PER_QUESTION = 4  # a rough guide for the quota estimate


def read_questions(path: Path = EVAL_PATH) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("question", "").strip()]


def _split(text: str | None, sep: str) -> list[str]:
    return [part.strip() for part in (text or "").split(sep) if part.strip()]


def _plain(text: str) -> str:
    return text.lower().replace("–", "-").replace("—", "-")


@dataclass
class Score:
    id: str
    run: int
    passed: bool
    failed: list[str] = field(default_factory=list)
    status: str = ""
    tools: list[str] = field(default_factory=list)
    seconds: float = 0.0
    answer: str = ""
    repaired: bool = False
    calls: str = ""  # every tool call with its arguments, and why it was refused


def _calls_text(answer: CopilotAnswer) -> str:
    return " || ".join(
        f"{c['tool']}({json.dumps(c.get('arguments', {}), ensure_ascii=False)})"
        + (f" REFUSED: {str(c['refused'])[:160]}" if c.get("refused") else "") for c in answer.tool_calls)


def score(row: dict, answer: CopilotAnswer, run: int = 1) -> Score:
    """Which of the row's expectations the answer meets. Only filled-in columns count."""
    text = _plain(answer.text)
    called = [c["tool"] for c in answer.tool_calls]
    failed = []
    statuses = _split(row.get("expect_status"), "|")
    if statuses and answer.status not in statuses:
        failed.append(f"status {answer.status}")
    missing_tools = [group for group in _split(row.get("expect_tools"), ";")
                     if not any(t in called for t in _split(group, "|"))]
    if missing_tools:
        failed.append(f"tools {missing_tools}")
    found = _numbers(answer.text)
    missing_numbers = [n for n in _split(row.get("expect_numbers"), ";")  # "609973|51.63": either
                       if not any(a.strip().replace(",", "") in found for a in n.split("|"))]
    if missing_numbers:
        failed.append(f"numbers {missing_numbers}")
    missing_phrases = [p for p in _split(row.get("expect_all"), ";") if _plain(p) not in text]
    if missing_phrases:
        failed.append(f"phrases {missing_phrases}")
    any_of = _split(row.get("expect_any"), "|")
    if any_of and not any(_plain(p) in text for p in any_of):
        failed.append(f"none of {any_of}")
    source = (row.get("expect_source") or "").strip()
    if source and not any(source.lower() in s["label"].lower() for s in answer.sources):
        failed.append(f"source '{source}' not cited")
    forbid = (row.get("forbid") or "").strip()
    if forbid and _plain(forbid) in text:
        failed.append(f"forbidden '{forbid}'")
    if answer.unknown_keys:
        failed.append(f"unknown keys {answer.unknown_keys}")
    if answer.unverified_numbers:
        failed.append(f"unverified numbers {answer.unverified_numbers}")
    if answer.misattributed:
        failed.append("misattributed " + ", ".join(f"{w['number']} to {w['said_of']}"
                                                   for w in answer.misattributed))
    if answer.quote_failures:
        failed.append(f"quotes not in passage ({len(answer.quote_failures)})")
    if answer.leaked:
        failed.append(f"tool command in answer ({len(answer.leaked)})")
    return Score(row["id"], run, not failed, failed, answer.status, called, answer.seconds,
                 answer.text, bool(answer.repaired), _calls_text(answer))


def run_eval(rows: list[dict], ask: Callable[[str], CopilotAnswer], runs: int = 1,
             pause: float = 0.0, echo: Callable[[str], None] = print) -> list[Score]:
    """Ask every question `runs` times. A question that errors counts as failed; running out
    of quota stops the run, since every later question would fail the same way."""
    scores = []
    for row in rows:
        for run in range(1, runs + 1):
            try:
                result = score(row, ask(row["question"]), run)
            except Exception as error:  # noqa: BLE001  (record it and keep going)
                result = Score(row["id"], run, False, [f"error {type(error).__name__}: {error}"[:200]])
                if is_quota_error(error):
                    scores.append(result)
                    echo(f"{row['id']:<22} stopped: out of quota. Try later, or use --pause.")
                    return scores
            scores.append(result)
            mark = "pass" if result.passed else "FAIL " + "; ".join(result.failed)
            echo(f"{row['id']:<22} run {run}: {mark}")
            if pause:
                time.sleep(pause)
    return scores


def summary(scores: list[Score]) -> str:
    if not scores:
        return "Nothing was scored."
    lines = []
    by_id: dict[str, list[Score]] = {}
    for item in scores:
        by_id.setdefault(item.id, []).append(item)
    passed = sum(s.passed for s in scores)
    lines.append(f"Passed {passed}/{len(scores)} answers ({100 * passed / len(scores):.0f}%).")
    groups = Counter()
    group_pass = Counter()
    for item in scores:
        group = {"r": "results", "s": "signals", "d": "documents", "n": "should say NOT FOUND",
                 "m": "results + documents"}.get(item.id.split("_")[0], "other")
        groups[group] += 1
        group_pass[group] += item.passed
    for group, total in groups.items():
        lines.append(f"  {group:<22} {group_pass[group]}/{total}")
    shaky = [i for i, items in by_id.items() if 0 < sum(s.passed for s in items) < len(items)]
    if shaky:
        lines.append(f"Passed on some runs only: {', '.join(shaky)}")
    reasons = Counter(f.split(" ")[0] for s in scores for f in s.failed)
    if reasons:
        lines.append("Failures by kind: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    revised = [s for s in scores if s.repaired]
    if revised:
        lines.append(f"Revised after the automatic check: {len(revised)} answers, "
                     f"{sum(s.passed for s in revised)} of them then passed.")
    seconds = [s.seconds for s in scores if s.seconds]
    if seconds:
        lines.append(f"Average {sum(seconds) / len(seconds):.1f}s and "
                     f"{sum(len(s.tools) for s in scores) / len(scores):.1f} tool calls per answer.")
    return "\n".join(lines)


def save(scores: list[Score], model: str, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"eval_{stamp}.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "run", "passed", "failed", "status", "tools", "seconds", "repaired",
                         "model", "answer", "calls"])
        for s in scores:
            writer.writerow([s.id, s.run, s.passed, " | ".join(s.failed), s.status, ";".join(s.tools),
                             s.seconds, s.repaired, model, s.answer, s.calls])
    return path


def main(argv: list[str] | None = None) -> int:
    from workbench import db
    from workbench.answer import DEFAULT_MODEL, make_model, model_problem
    from workbench.copilot import Conversation, ask_with_fallback, open_tools
    from workbench.library import DEFAULT_EMBEDDINGS, INDEX_DIR

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=EVAL_PATH)
    parser.add_argument("--ids", help="only these question ids, comma separated")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between questions")
    parser.add_argument("--model", default=os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL))
    parser.add_argument("--fallback-model", default=os.environ.get("WORKBENCH_FALLBACK_MODEL"))
    parser.add_argument("--router", action="store_true", default=os.environ.get("WORKBENCH_ROUTER") == "1")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--embeddings", default=os.environ.get("WORKBENCH_EMBEDDINGS", DEFAULT_EMBEDDINGS))
    args = parser.parse_args(argv)

    problem = model_problem(args.model)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    rows = read_questions(args.questions)
    if args.ids:
        wanted = set(_split(args.ids, ","))
        rows = [r for r in rows if r["id"] in wanted]
    results, signals, library, con = open_tools(args.db, args.index_dir, args.embeddings)
    print(f"{len(rows)} questions x {args.runs} run(s) with {args.model}: "
          f"about {len(rows) * args.runs * CALLS_PER_QUESTION} model calls.\n")

    def ask(question: str) -> CopilotAnswer:
        return ask_with_fallback(question, [args.model, args.fallback_model], make_model,
                                 results=results, library=library, signals=signals,
                                 conversation=Conversation(), use_router=args.router, log_path=None)

    scores = run_eval(rows, ask, runs=args.runs, pause=args.pause)
    print("\n" + summary(scores))
    print(f"\nDetails saved in {save(scores, args.model)}")
    if con is not None:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
