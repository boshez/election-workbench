"""The copilot: an agent that answers questions with the workbench's tools.

It is a LangGraph agent (LangChain's create_agent) with these tools:
- results: list_contests, contest_results, winners_by_area, candidate_history,
  find_areas and candidate_swing, over the results database;
- signals: list_signals and attention, over daily Wikipedia pageviews;
- calculate: arithmetic on numbers that already came back from a tool;
- search_documents: the document library.

Every tool result gets a key, T1, T2... for results, calculations and signals, and
D1, D2... for document excerpts, and the model must cite those keys.

The rules in the prompt are also checked in code after the model answers:
- every cited key must exist in this conversation,
- an answer with no valid citation is marked "unsupported",
- every number of 100 or more, and every decimal, must appear in a tool result,
  the question or a tool's arguments; others are listed as unverified,
- a quote placed before a document key must really be in that passage,
- calculate refuses inputs that no tool returned, so its results stay checkable.

A Conversation carries memory between questions: earlier results stay citable and the
model sees the last few turns, so follow-ups such as "and in 2016?" work.

Run from the project folder:
    uv run python -m workbench.copilot "Who won the 2022 presidential race in Cebu?"
    uv run python -m workbench.copilot --verbose "..."     # also show each tool call
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from workbench.library import ROOT, Library
from workbench.text import display_name
from workbench.tools import ResultsTools, ToolError

LOG_PATH = ROOT / "data" / "logs" / "copilot_log.jsonl"
MAX_ROWS = 40           # rows per tool result the model sees
RECURSION_LIMIT = 24    # agent steps before giving up (about 11 tool calls)
MEMORY_TURNS = 3        # earlier question-and-answer turns the model sees again
NAME_COLUMNS = ("candidate", "leader", "runner_up", "leader_before", "leader_after")

SYSTEM_PROMPT = """You are the copilot of an election modelling team's workbench.

Tools:
- Results tools read a database of Philippine election results: votes per candidate per city or
  municipality, 2007 to 2025. candidate_swing compares one candidate's share by area across two
  races; scenario_swing asks "what if N points moved from one candidate to another everywhere?".
  Each result comes with notes on coverage and how to read it.
- calculate does arithmetic (difference, sum, percent change, share, ratio) on numbers copied
  from earlier tool results.
- list_signals and attention read daily Wikipedia pageviews: attention to people, issues and
  pastimes in the Philippines and Pakistan.
- search_documents searches the team's document library: rules, methods, plans, research
  briefs and write-ups, including notes on data sources such as Google Trends, GDELT and
  Wikipedia, and the cultural index guide.

Rules:
1. Every number in your answer must come from a tool result in this conversation, copied as
   written. Never calculate in your head: for a difference, sum, change or share, call calculate
   with numbers copied from earlier results, and cite its key.
2. Cite every fact with its key in square brackets, like [T1] or [D3]. When you cite a document
   excerpt (a D key), put a short exact quote from it, 3 to 15 words, in double quotes just
   before the key, for example: start with "poll movements as the target" [D1].
3. If the tools do not answer the question, start your reply with NOT FOUND and say what is
   missing. Search the documents before deciding that. If the documents mention the topic but
   not the fact asked for, it is still NOT FOUND: start with NOT FOUND, then say what they do
   cover, with citations.
4. Check names before filtering: find_areas for places, list_contests for years and positions,
   list_signals for signal names. Positions are in capitals, for example PRESIDENT, SENATOR.
5. If a tool replies AMBIGUOUS, ask the user which one they mean, listing the options in one
   sentence. Do not pick one yourself.
6. Read the notes that come back with each result and mention any that change the meaning.
7. Write people's names as in the *_name fields (Bongbong Marcos, not MARCOS, BONGBONG).
8. Earlier questions and results in this conversation are still available for follow-ups.
9. Be brief: a few sentences or a short table."""

ROUTER_PROMPT = """Classify this question for an election modelling workbench. Reply with one word:
results - Philippine election results, candidates, votes, swings, or Wikipedia attention to people and issues
documents - the team's documents: methods, the cultural index guide, plans, research briefs
both - needs results and documents
out_of_scope - anything else

Question: {question}"""
ROUTES = ("results", "documents", "both", "out_of_scope")
OUT_OF_SCOPE = ("NOT FOUND. That is outside what the workbench covers: Philippine election results "
                "(2007 to 2025), Wikipedia attention signals for the Philippines and Pakistan, and "
                "the team's documents.")

Level = Literal["national", "region", "province", "district", "city"]


# ------------------------------------------------------------------- evidence

@dataclass
class Evidence:
    key: str
    kind: str        # "results", "signal", "calculation" or "document"
    tool: str
    arguments: dict
    label: str
    text: str        # exactly what the model saw, used for the number and quote checks
    notes: list[str] = field(default_factory=list)  # the tool's caveats, shown to the user


class Session:
    """Keys every tool result so the answer's citations can be checked afterwards.

    on_call, if set, is called with (tool name, arguments) as each tool starts, so a
    page can show progress.
    """

    def __init__(self, on_call: Callable[[str, dict], None] | None = None):
        self.evidence: dict[str, Evidence] = {}
        self.calls: list[dict] = []
        self.questions: list[str] = []
        self.on_call = on_call
        self._by_chunk: dict[str, str] = {}
        self._counts = {"T": 0, "D": 0}

    def _next(self, prefix: str) -> str:
        self._counts[prefix] += 1
        return f"{prefix}{self._counts[prefix]}"

    def start_call(self, tool: str, arguments: dict) -> None:
        self.calls.append({"tool": tool, "arguments": dict(arguments)})
        if self.on_call is not None:
            try:
                self.on_call(tool, dict(arguments))
            except Exception as error:  # noqa: BLE001  (showing progress must never break an answer)
                print(f"Progress display failed: {error!r}", file=sys.stderr)

    def add_result(self, tool: str, arguments: dict, label: str, text: str,
                   notes: list[str] | None = None, kind: str = "results") -> str:
        key = self._next("T")
        self.evidence[key] = Evidence(key, kind, tool, arguments, label, text, notes or [])
        return key

    def add_excerpt(self, chunk_id: str, arguments: dict, label: str, text: str) -> str:
        if chunk_id in self._by_chunk:  # the same passage keeps the same key
            return self._by_chunk[chunk_id]
        key = self._next("D")
        self._by_chunk[chunk_id] = key
        self.evidence[key] = Evidence(key, "document", "search_documents", arguments, label, text)
        return key

    def allowed_text(self) -> str:
        """Everything a number in an answer may legitimately come from."""
        return "\n".join(self.questions + [e.text for e in self.evidence.values()]
                         + [json.dumps(c["arguments"], default=str) for c in self.calls])


@dataclass
class Conversation:
    """Memory between questions: one Session (keys keep counting) and the message history."""
    session: Session = field(default_factory=Session)
    messages: list = field(default_factory=list)
    turns: int = 0

    def recent(self, keep_turns: int = MEMORY_TURNS) -> list:
        """The last keep_turns question-and-answer turns, cut at a question so tool calls stay paired."""
        starts = [i for i, m in enumerate(self.messages) if getattr(m, "type", "") == "human"]
        if keep_turns <= 0 or not starts:
            return []
        return list(self.messages[starts[-keep_turns] if len(starts) >= keep_turns else starts[0]:])


# ---------------------------------------------------------------------- tools

class NoArgs(BaseModel):
    pass


class ListContestsArgs(BaseModel):
    year: int | None = Field(None, description="Election year, or leave out for all years")


class ContestResultsArgs(BaseModel):
    year: int = Field(description="Election year, e.g. 2022")
    position: str = Field(description="Position in capitals, e.g. PRESIDENT, SENATOR, GOVERNOR")
    level: Level = Field("national", description="Geographic level to break results down by")
    region: str | None = Field(None, description="Only this region")
    province: str | None = Field(None, description="Only this province")
    city: str | None = Field(None, description="Only this city or municipality")
    top_n: int = Field(10, description="Candidates to show per area")


class WinnersArgs(BaseModel):
    year: int = Field(description="Election year")
    position: str = Field(description="A single-seat position in capitals, e.g. GOVERNOR, MAYOR")
    level: Level = Field("province", description="Geographic level of the areas")
    region: str | None = Field(None, description="Only this region")
    province: str | None = Field(None, description="Only this province")
    leader: str | None = Field(None, description="Last name: keep only the areas this candidate led")


class CandidateHistoryArgs(BaseModel):
    last_name: str = Field(description="Candidate's last name")
    first_name: str | None = Field(None, description="Start of the first name, to narrow it down")


class FindAreasArgs(BaseModel):
    query: str = Field(description="Part of a region, province or city name")
    year: int | None = Field(None, description="Only areas present in this year")


class SwingArgs(BaseModel):
    last_name: str = Field(description="Candidate's last name")
    year_a: int = Field(description="Year of the earlier race, e.g. 2016")
    position_a: str = Field(description="Position of the earlier race, e.g. VICE PRESIDENT")
    year_b: int = Field(description="Year of the later race, e.g. 2022")
    position_b: str = Field(description="Position of the later race, e.g. PRESIDENT")
    level: Level = Field("province", description="Geographic level of the areas")
    first_name: str | None = Field(None, description="Start of the first name, if several share the last name")
    region: str | None = Field(None, description="Only this region")


class ScenarioArgs(BaseModel):
    year: int = Field(description="Election year of the results to start from, e.g. 2022")
    position: str = Field(description="A single-seat position in capitals, e.g. PRESIDENT, GOVERNOR")
    gainer: str = Field(description="Last name of the candidate who gains, e.g. Robredo")
    loser: str = Field(description="Last name of the candidate who loses, e.g. Marcos")
    points: float = Field(description="Percentage points of each area's vote that move, e.g. 3")
    level: Level = Field("province", description="Geographic level of the areas")
    region: str | None = Field(None, description="Only this region")


class AttentionArgs(BaseModel):
    article: str = Field(description="Article name from list_signals, e.g. Bongbong_Marcos")
    start: str | None = Field(None, description="First day, YYYY-MM-DD (default: a year before the end)")
    end: str | None = Field(None, description="Last day, YYYY-MM-DD (default: the latest data)")
    period: Literal["auto", "day", "week", "month"] = Field("auto", description="How to add up the days")


class CalculateArgs(BaseModel):
    operation: Literal["difference", "sum", "percent_change", "share_pct", "ratio"] = Field(
        description="difference: a - b; sum: all values; percent_change: (b - a) / a * 100 with a "
                    "the old value and b the new; share_pct: a / b * 100; ratio: a / b")
    values: list[float] = Field(description="Numbers copied exactly from earlier tool results, in order a, b, ...")
    labels: list[str] | None = Field(None, description="What each value is, e.g. ['Robredo 2016', 'Marcos 2016']")


class SearchDocumentsArgs(BaseModel):
    query: str = Field(description="What to look for, in plain words")
    country: str | None = Field(None, description="Country code, e.g. PH or PK")
    doc_type: str | None = Field(None, description="Document type from the catalog, e.g. law, plan")
    year_from: int | None = Field(None, description="Earliest document year")
    year_to: int | None = Field(None, description="Latest document year")
    k: int = Field(5, description="Number of excerpts to return")


def _compact(arguments: dict) -> dict:
    return {k: v for k, v in arguments.items() if v is not None}


def build_tools(session: Session, results: ResultsTools | None, library: Library | None,
                signals=None, kinds: set[str] | None = None) -> list:
    """The agent's tools. kinds limits them to some of: results, signals, documents."""
    from langchain_core.tools import StructuredTool

    kinds = kinds or {"results", "signals", "documents"}
    tools = []
    specs = []
    if results is not None and "results" in kinds:
        specs += [
            ("list_contests", results.list_contests, ListContestsArgs, "results"),
            ("contest_results", results.contest_results, ContestResultsArgs, "results"),
            ("winners_by_area", results.winners_by_area, WinnersArgs, "results"),
            ("candidate_history", results.candidate_history, CandidateHistoryArgs, "results"),
            ("find_areas", results.find_areas, FindAreasArgs, "results"),
            ("candidate_swing", results.candidate_swing, SwingArgs, "results"),
            ("scenario_swing", results.scenario_swing, ScenarioArgs, "results"),
        ]
    if signals is not None and kinds & {"results", "signals"}:
        specs += [
            ("list_signals", signals.list_signals, NoArgs, "signal"),
            ("attention", signals.attention, AttentionArgs, "signal"),
        ]
    guards = ({"contest_results": _province_guard(session, results, "national"),
               "winners_by_area": _province_guard(session, results, "province")}
              if results is not None else {})
    for name, method, schema, kind in specs:
        tools.append(StructuredTool.from_function(
            _results_runner(session, name, method, kind, guards.get(name)), name=name,
            description=inspect.getdoc(method), args_schema=schema))
    if specs:
        tools.append(StructuredTool.from_function(
            _calculator(session), name="calculate", args_schema=CalculateArgs,
            description="Arithmetic on numbers that came back from earlier tool results: "
                        "difference, sum, percent_change, share_pct or ratio. Inputs that no "
                        "tool returned are refused."))

    if library is not None and "documents" in kinds:
        def search_documents(**arguments) -> str:
            arguments = _compact(arguments)
            session.start_call("search_documents", arguments)
            query, k = arguments.pop("query"), arguments.pop("k", 5)
            hits = library.search(query, k=k, **arguments)
            question = session.questions[-1] if session.questions else ""
            if question and question.strip().lower() != query.strip().lower():
                # The user's own words often match a heading the model's paraphrase misses.
                hits = merge_hits(hits, library.search(question, k=k, **arguments), limit=k + 2)
            if not hits:
                return "No documents match this search."
            blocks = []
            for hit in hits:
                key = session.add_excerpt(hit.chunk_id, {"query": query, **arguments},
                                          f"{hit.label()} ({hit.metadata.get('file')})", hit.text)
                blocks.append(f"[{key}] {hit.label()}\n{hit.text.strip()}")
            session.calls[-1]["keys"] = sorted({b[1:b.index("]")] for b in blocks})
            return "\n\n".join(blocks)

        tools.append(StructuredTool.from_function(
            search_documents, name="search_documents", args_schema=SearchDocumentsArgs,
            description="Search the team's document library and return numbered excerpts to cite."))
    return tools


def merge_hits(first: list, second: list, limit: int) -> list:
    """Take hits from both lists in turn, best first, without repeating a passage."""
    merged, seen = [], set()
    for pair in zip(first + [None] * len(second), second + [None] * len(first)):
        for hit in pair:
            if hit is not None and hit.chunk_id not in seen and len(merged) < limit:
                seen.add(hit.chunk_id)
                merged.append(hit)
    return merged


def _with_names(rows: list[dict]) -> list[dict]:
    """Add readable names next to the stored ones: "MARCOS, BONGBONG" gets "Bongbong Marcos"."""
    for row in rows:
        for column in NAME_COLUMNS:
            if row.get(column):
                row[f"{column}_name"] = display_name(row[column])
    return rows


_PROVINCE_WORD = re.compile(r"\bprovinc", re.IGNORECASE)
WHOLE_PROVINCE_LEVELS = {"national", "region", "province"}  # with a province filter: one total


def _province_guard(session: Session, results: ResultsTools, default_level: str):
    """Before a province-wide total, check the user did mean the province: "Who led Quezon?"
    could be Quezon City. Refuses (as AMBIGUOUS) only when the readings have different leaders
    and no recent question in this conversation says "province"."""
    def guard(arguments: dict) -> None:
        province = arguments.get("province")
        if not province or arguments.get("city"):
            return
        if arguments.get("level", default_level) not in WHOLE_PROVINCE_LEVELS:
            return  # towns or districts inside the province: the province is clearly meant
        if any(_PROVINCE_WORD.search(q) for q in session.questions[-(MEMORY_TURNS + 1):]):
            return
        message = results.province_reading_conflict(arguments["year"], arguments["position"], province)
        if message:
            raise ToolError(message)
    return guard


def _results_runner(session: Session, name: str, method, kind: str = "results", guard=None):
    def run(**arguments) -> str:
        arguments = _compact(arguments)
        session.start_call(name, arguments)
        try:
            if guard is not None:
                guard(arguments)
            result = method(**arguments)
        except ToolError as error:
            session.calls[-1]["refused"] = str(error)
            if str(error).startswith("AMBIGUOUS"):
                return f"Tool refused (no key, nothing to cite): {error}"
            return (f"Tool refused (no key, nothing to cite): {error} Retry with corrected "
                    "arguments; if the question cannot be answered this way, reply starting "
                    "with NOT FOUND and say why.")
        payload = result.to_dict(max_rows=MAX_ROWS)
        if payload["truncated"]:
            payload["notes"] = [f"Only the first {MAX_ROWS} of {payload['row_count']} rows are shown. "
                                "Do not describe the rest; narrow the question and call again."] + payload["notes"]
        payload["rows"] = _with_names(payload["rows"])
        text = json.dumps({k: payload[k] for k in ("row_count", "truncated", "rows", "notes")},
                          default=str, ensure_ascii=False)
        source = (result.provenance[0].get("file_name") if result.provenance else None) or "the database"
        label = f"{name}({', '.join(f'{k}={v}' for k, v in arguments.items())}) from {source}"
        caveats = [n for n in result.notes if not n.startswith("Filtered to")]  # those repeat the arguments
        key = session.add_result(name, arguments, label, text, caveats, kind=kind)
        session.calls[-1]["key"] = key
        return f"Result key: {key}\n{text}"
    return run


# ---------------------------------------------------------------- calculator

def _plain(value: float) -> str:
    """A number in the same form _numbers gives: no commas, no trailing zeros."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.10f}".rstrip("0").rstrip(".")


def _shown(value: float, decimals: int) -> str:
    if decimals == 0 and float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.{decimals}f}"


def _calculator(session: Session):
    def calculate(operation: str, values: list[float], labels: list[str] | None = None) -> str:
        shown = [int(v) if float(v).is_integer() else v for v in values]
        arguments = _compact({"operation": operation, "values": shown, "labels": labels})
        session.start_call("calculate", arguments)

        def refuse(message: str) -> str:
            session.calls[-1]["refused"] = message
            return f"Tool refused (no key, nothing to cite): {message}"

        allowed = _numbers("\n".join(session.questions + [e.text for e in session.evidence.values()]))
        missing = [_shown(v, 2 if not float(v).is_integer() else 0) for v in values
                   if _plain(v) not in allowed]
        if missing:
            return refuse(f"these inputs are in no tool result: {missing}. Copy numbers exactly "
                          "from earlier results, or look them up first.")
        pairwise = operation != "sum"
        if pairwise and len(values) != 2:
            return refuse(f"{operation} takes exactly two values (a, b).")
        if not pairwise and len(values) < 2:
            return refuse("sum takes two or more values.")
        names = (labels or []) + [f"value {i + 1}" for i in range(len(labels or []), len(values))]
        a, b = (values + [0, 0])[:2]
        if operation in {"percent_change", "share_pct", "ratio"} and (a if operation == "percent_change" else b) == 0:
            return refuse("division by zero.")
        whole = all(float(v).is_integer() for v in values)
        if operation == "difference":
            result, decimals, formula = a - b, 0 if whole else 2, f"{names[0]} - {names[1]}"
        elif operation == "sum":
            result, decimals, formula = sum(values), 0 if whole else 2, " + ".join(names)
        elif operation == "percent_change":
            result, decimals, formula = (b - a) / a * 100, 2, f"({names[1]} - {names[0]}) / {names[0]} x 100"
        elif operation == "share_pct":
            result, decimals, formula = a / b * 100, 2, f"{names[0]} / {names[1]} x 100"
        else:
            result, decimals, formula = a / b, 4, f"{names[0]} / {names[1]}"
        result = round(result, decimals)
        inputs = ", ".join(f"{n} = {_shown(v, 0 if float(v).is_integer() else 2)}" for n, v in zip(names, values))
        text = f"{operation}: {formula} = {_shown(result, decimals)} (inputs: {inputs})"
        label = f"calculate({operation}: {inputs})"
        key = session.add_result("calculate", arguments, label, text, kind="calculation")
        session.calls[-1]["key"] = key
        return f"Result key: {key}\n{text}"
    return calculate


# --------------------------------------------------------------------- checks

_BRACKETS = re.compile(r"\[([^\]]+)\]")
_KEY = re.compile(r"^[TD]\d+$")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_NOT_FOUND = re.compile(r"(?:^|\n)[\s>*_#-]*NOT FOUND", re.IGNORECASE)
_NOT_FOUND_PROSE = re.compile(  # "The documents do not contain ...", "I couldn't find ..."
    r"^\W*(?:(?:the|our|these|none of the)\s+)?(?:documents?|library|sources?|excerpts?|passages?|"
    r"search results?|data(?:base)?)\b[^.?!\n]{0,60}?\b(?:do(?:es)?\s+not|don't|doesn't|did\s+not|"
    r"didn't)\s+(?:contain|include|have|mention|say|give|state|cover|provide|show|report)\b"
    r"|^\W*none of the (?:documents|sources|excerpts|passages)\b"
    r"|^\W*(?:I\s+)?(?:could\s*not|couldn't|cannot|can't|did\s+not|didn't)\s+find\b"
    r"|^\W*(?:there\s+is\s+|I\s+found\s+)?no\s+(?:information|data|figures?|mention|record)\s+"
    r"(?:about|on|of|for)\b", re.IGNORECASE)
_QUOTED = re.compile(r"[\"“]([^\"“”]{6,400})[\"”]\s*[,.;:]?\s*\[([^\]]+)\]")


def cited_keys(text: str) -> list[str]:
    keys = []
    for group in _BRACKETS.findall(text):
        for part in re.split(r"[,;\s]+", group):
            if _KEY.match(part.strip()) and part.strip() not in keys:
                keys.append(part.strip())
    return keys


def _keys_in(group: str) -> list[str]:
    return [p.strip() for p in re.split(r"[,;\s]+", group) if _KEY.match(p.strip())]


def _numbers(text: str) -> set[str]:
    found = set()
    for raw in _NUMBER.findall(text):
        value = raw.replace(",", "").rstrip(".")
        if "." in value:
            value = value.rstrip("0").rstrip(".") if value.count(".") == 1 else value
        found.add(value)
    return found


_YEAR = re.compile(r"(?<![\w.,])(?:19[5-9]\d|20[0-4]\d)(?![\w.,]\d)")


def unverified_numbers(answer: str, allowed_text: str) -> list[str]:
    """Numbers in the answer (100 or more, or with decimals) that no tool result contains.

    Plain years (1950 to 2049, written without a comma) are not checked: they name
    elections and dates, and are not figures from the data.
    """
    stripped = _YEAR.sub(" ", _BRACKETS.sub(" ", answer))  # citation keys and years are not figures
    allowed = _numbers(allowed_text)
    out = []
    for value in sorted(_numbers(stripped)):
        is_decimal = "." in value
        if not is_decimal and int(value) < 100:
            continue  # ranks, seat counts and other small numbers are not checked
        if value not in allowed:
            out.append(value)
    return out


def _words(text: str) -> str:
    """Lowercase words only, so a quote matches across punctuation, markdown and line breaks."""
    return " ".join(re.findall(r"[a-z0-9%]+", text.lower().replace("’", "'")))


_LINK = re.compile(r"\[([^\]]*)\]\([^)\s]*\)")


def _unlink(text: str) -> str:
    """"[request](https://foi.gov.ph/...)" -> "request": a quote copies the words, not the address."""
    return _LINK.sub(r"\1", text)


TOOL_NAMES = ("list_contests", "contest_results", "winners_by_area", "candidate_history", "find_areas",
              "candidate_swing", "scenario_swing", "calculate", "list_signals", "attention",
              "search_documents")
_TOOL_TEXT = re.compile(r"\[\s*(?:" + "|".join(TOOL_NAMES) + r")\b[^\]\n]{0,80}"
                        r"|\b(?:" + "|".join(TOOL_NAMES) + r")\s*\(\s*\w+\s*=[^)\n]{0,60}")


def leaked_tool_calls(answer: str) -> list[str]:
    """Tool commands written into the answer instead of run ("[calculate with values: ...]")."""
    return [m.group(0).strip() for m in _TOOL_TEXT.finditer(answer)]


def check_quotes(answer: str, evidence: dict[str, Evidence]) -> tuple[list[dict], list[str]]:
    """Quotes placed before document keys that are not in those passages, and document keys
    cited without a quote."""
    failures, quoted_at = [], set()
    for match in _QUOTED.finditer(answer):
        keys = [k for k in _keys_in(match.group(2)) if k.startswith("D") and k in evidence]
        if not keys:
            continue
        quoted_at.add(match.start(2) - 1)
        quote = match.group(1)
        pieces = [p for p in re.split(r"\.\.\.|…", quote) if _words(p)]  # an elided quote
        if not any(all(_words(p) in _words(evidence[k].text) or _words(p) in _words(_unlink(evidence[k].text))
                       for p in pieces) for k in keys):
            failures.append({"keys": keys, "quote": quote})
    unquoted = []
    for bracket in _BRACKETS.finditer(answer):
        if bracket.start() in quoted_at:
            continue
        unquoted += [k for k in _keys_in(bracket.group(1))
                     if k.startswith("D") and k in evidence and k not in unquoted]
    return failures, unquoted


# ------------------------------------------------- which name a number belongs to

PERSON_FIELDS = ("candidate", "leader", "runner_up", "leader_before", "leader_after")
PLACE_FIELDS = ("region", "province", "city", "district", "area")
_CLAUSE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _last(name: str) -> str:
    return str(name).split(",", 1)[0].strip().upper()


def _row_contexts(tool: str, arguments: dict, row: dict) -> list[tuple[set, set, set]]:
    """(numbers, people, places) groups for one result row. Columns that belong to one person
    (leader_votes, runner_up_votes, gainer_share_after...) are grouped with that person only."""
    places = set()
    for field in PLACE_FIELDS:
        if row.get(field):
            places |= {part.strip().upper() for part in str(row[field]).split(" / ") if part.strip()}
    for field in ("province", "city", "region"):
        if arguments.get(field):
            places.add(str(arguments[field]).upper())
    owners = {"leader_": row.get("leader"), "runner_up_": row.get("runner_up"),
              "gainer_": arguments.get("gainer"), "loser_": arguments.get("loser"),
              "swing_to_flip_pts": arguments.get("gainer")}  # the gainer's distance to the lead
    people = {_last(row[f]) for f in PERSON_FIELDS if row.get(f)}
    if arguments.get("last_name"):
        people.add(_last(arguments["last_name"]))
    groups: dict[str, set] = {}
    for field, value in row.items():
        if value is None or isinstance(value, (bool, float)) and value != value \
                or isinstance(value, bool) or field in PERSON_FIELDS + PLACE_FIELDS:
            continue
        owner = next((prefix for prefix in owners if field.startswith(prefix) and owners[prefix]), "")
        groups.setdefault(owner, set()).update(_numbers(str(value)))
    out = []
    for owner, numbers in groups.items():
        who = {_last(owners[owner])} if owner else people
        out.append((numbers, who, places))
    return out


def misattributed_numbers(answer: str, evidence: dict[str, Evidence], question: str = "") -> list[dict]:
    """Numbers the answer pins on a person or place whose tool row does not hold them.

    Each number is paired with the nearest person and the nearest place named in the
    same sentence (before it if any, else after it). The number must be in a row for
    that person and that place. Numbers from documents, calculations, signals or the
    question, and numbers in rows with no names, are not judged.
    """
    contexts, skip = [], _numbers(question)
    for ev in evidence.values():
        if ev.kind in ("document", "signal", "calculation"):
            skip |= _numbers(ev.text)
            continue
        try:
            payload = json.loads(ev.text)
        except ValueError:
            continue
        for row in payload.get("rows", []):
            contexts += _row_contexts(ev.tool, ev.arguments, row)
    people_vocab = set().union(*(c[1] for c in contexts)) if contexts else set()
    place_vocab = set().union(*(c[2] for c in contexts)) if contexts else set()
    for ev in evidence.values():  # notes, with the names they mention
        if ev.kind != "results":
            continue
        for note in json.loads(ev.text).get("notes", []):
            upper = note.upper()
            contexts.append((_numbers(note), {p for p in people_vocab if p in upper},
                             {p for p in place_vocab if p in upper}))

    def mentions(clause: str, vocab: set) -> list[tuple[int, str]]:
        found = []
        for name in sorted(vocab, key=len, reverse=True):
            flags = re.IGNORECASE if len(name) > 3 else 0
            pattern = re.escape(name if len(name) > 3 else name.title())
            for m in re.finditer(rf"(?<![A-Za-z]){pattern}(?![A-Za-z])", clause, flags):
                if not any(start <= m.start() < start + len(other) for start, other in found):
                    found.append((m.start(), name))
        return found

    out, seen = [], set()
    text = _YEAR.sub(lambda m: " " * len(m.group()), _BRACKETS.sub(lambda m: " " * len(m.group()), answer))
    for clause in _CLAUSE.split(text):
        people, places = mentions(clause, people_vocab), mentions(clause, place_vocab)
        for number in _NUMBER.finditer(clause):
            value = next(iter(_numbers(number.group())), "")
            if not value or value in skip or ("." not in value and int(value) < 100):
                continue
            holders = [c for c in contexts if value in c[0]]
            if not holders:
                continue  # not in any result: the number check reports it
            for kind, found in ((1, people), (2, places)):
                if not found:
                    continue
                before = [f for f in found if f[0] < number.start()]
                name = (max(before) if before else min(found))[1]
                judged = [c for c in holders if c[kind]]
                if not judged or any(name in c[kind] for c in judged):
                    continue
                owners = sorted(set().union(*(c[kind] for c in judged)))[:4]
                key = (number.group(), name)
                if key not in seen:
                    seen.add(key)
                    out.append({"number": number.group(), "said_of": name, "belongs_to": owners})
    return out


def is_quota_error(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}"
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower() \
        or "quota" in text.lower()


# --------------------------------------------------------------------- answer

@dataclass
class CopilotAnswer:
    question: str
    status: str  # answered, not_found, unsupported, clarify, gave_up
    text: str
    sources: list[dict] = field(default_factory=list)
    unknown_keys: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    model: str = ""
    uncited: list[dict] = field(default_factory=list)  # evidence returned this turn but not cited
    data_notes: list[dict] = field(default_factory=list)  # caveats on the cited results
    quote_failures: list[dict] = field(default_factory=list)  # quotes not in the cited passage
    unquoted_citations: list[str] = field(default_factory=list)  # document keys cited without a quote
    turn: int = 1
    route: str | None = None
    seconds: float = 0.0
    repaired: list[str] = field(default_factory=list)  # problems sent back to the model once
    misattributed: list[dict] = field(default_factory=list)  # numbers pinned on the wrong name
    leaked: list[str] = field(default_factory=list)  # tool commands written into the text

    def render(self, verbose: bool = False) -> str:
        lines = []
        if verbose and self.tool_calls:
            lines.append("Tool calls:" + (f" (route: {self.route})" if self.route else ""))
            for call in self.tool_calls:
                if call.get("refused"):
                    tag = "refused"
                else:
                    tag = call.get("key") or ",".join(call.get("keys", [])) or "-"
                lines.append(f"  {call['tool']}({json.dumps(call['arguments'], ensure_ascii=False)}) -> {tag}")
            if self.uncited:
                lines.append("Returned but not cited:")
                lines.extend(f"  [{e['key']}] {e['label']}" for e in self.uncited)
            lines.append("")
        if self.status == "unsupported":
            lines.append("WARNING: this answer cites no tool result, so treat it as unsupported.\n")
        if self.status == "gave_up":
            lines.append("The copilot hit its step limit before finishing.\n")
        lines.append(self.text)
        if self.repaired:
            lines.append(f"\n(Checked and revised once: {'; '.join(self.repaired)})")
        if self.unknown_keys:
            lines.append(f"\nWarning: cites {self.unknown_keys}, which no tool returned.")
        if self.unverified_numbers:
            lines.append(f"Warning: these numbers appear in no tool result: {', '.join(self.unverified_numbers)}")
        for failure in self.quote_failures:
            lines.append(f"Warning: the quote \"{failure['quote']}\" is not in {', '.join(failure['keys'])}.")
        for wrong in self.misattributed:
            lines.append(f"Warning: {wrong['number']} is not {wrong['said_of'].title()}'s figure "
                         f"(the data has it for {', '.join(wrong['belongs_to'])}).")
        for command in self.leaked:
            lines.append(f"Warning: the answer contains a tool command instead of its result: {command}")
        if self.unquoted_citations:
            lines.append(f"Note: {', '.join(self.unquoted_citations)} cited without a quote to check.")
        if self.sources:
            lines.append("\nSources:")
            for source in self.sources:
                lines.append(f"  [{source['key']}] {source['label']}")
        if self.data_notes:
            lines.append("\nNotes from the data (added by code, whatever the answer says):")
            lines.extend(f"  [{n['key']}] {n['note']}" for n in self.data_notes)
        return "\n".join(lines).strip()


def answer_record(answer: CopilotAnswer) -> dict:
    """What gets logged for one answer."""
    return asdict(answer)


def _text_of(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    return "".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()


def route_question(model, question: str) -> str:
    """One cheap model call that sorts the question; anything unclear counts as "both"."""
    reply = _text_of(model.invoke(ROUTER_PROMPT.format(question=question))).lower()
    for route in ROUTES:
        if route in reply.replace("-", "_").replace(" ", "_"):
            return route
    return "both"


REPAIR_INTRO = ("[Automatic check, not from the user] Your last reply has problems. "
                "Fix them and give your full answer again:")


@dataclass
class _Assessment:
    status: str
    keys: list[str]
    known: list[str]
    unknown: list[str]
    unverified: list[str]
    quote_failures: list[dict]
    unquoted: list[str]
    misattributed: list[dict] = field(default_factory=list)
    leaked: list[str] = field(default_factory=list)


def says_not_found(text: str, known: list[str]) -> bool:
    """NOT FOUND, or the same said in words as the first sentence ("The documents do not
    contain ...") of an answer that cites no data result."""
    if _NOT_FOUND.search(text):  # at the start of the reply or of any line
        return True
    first = re.split(r"(?<=[.!?])\s|\n", text.strip(), maxsplit=1)[0]
    return bool(_NOT_FOUND_PROSE.search(first)) and not any(k.startswith("T") for k in known)


def _assess(text: str, gave_up: bool, calls: list[dict], session: Session) -> _Assessment:
    keys = cited_keys(text)
    known = [k for k in keys if k in session.evidence]
    asked_back = any(str(c.get("refused", "")).startswith("AMBIGUOUS") for c in calls)
    if gave_up:
        status = "gave_up"
    elif says_not_found(text, known):
        status = "not_found"
    elif asked_back and (text.rstrip(" *_\n").endswith("?") or not known):
        status = "clarify" if "?" in text else "unsupported"  # it asked which place was meant
    elif known:
        status = "answered"
    else:
        status = "unsupported"
    failures, unquoted = check_quotes(text, {k: session.evidence[k] for k in known})
    bare_question = status == "clarify" and not known
    unverified = [] if bare_question else unverified_numbers(text, session.allowed_text())
    misattributed = ([] if bare_question else misattributed_numbers(
        text, session.evidence, session.questions[-1] if session.questions else ""))
    return _Assessment(status, keys, known, [k for k in keys if k not in session.evidence],
                       unverified, failures, unquoted, misattributed, leaked_tool_calls(text))


def _problems(check: _Assessment, calls: list[dict], can_search: bool) -> list[str]:
    """What to send back to the model, in its own terms. Empty means the answer stands."""
    out = []
    if check.unknown:
        out.append(f"It cites {', '.join(check.unknown)}, which no tool returned (a refused call "
                   "has no key). Cite only keys that tools returned.")
    if check.unverified:
        out.append(f"These numbers are in no tool result: {', '.join(check.unverified)}. Remove "
                   "them, or work them out with calculate and cite its key.")
    for failure in check.quote_failures:
        out.append(f"The quote \"{failure['quote']}\" is not in {', '.join(failure['keys'])}. "
                   "Quote the passage word for word.")
    for wrong in check.misattributed:
        out.append(f"{wrong['number']} is not {wrong['said_of'].title()}'s figure in the tool results "
                   f"(it goes with {', '.join(wrong['belongs_to'])}). Pair each number with the right "
                   "name and place.")
    for command in check.leaked:
        out.append(f"It contains a tool command instead of its result ({command}). Call the tool, "
                   "cite its key, and write the result in words.")
    if check.status == "unsupported":
        out.append("It cites no tool result. If the tools answered the question, cite their keys; "
                   "if they did not, start your reply with NOT FOUND and say why.")
    searched = any(c["tool"] == "search_documents" for c in calls)
    if check.status == "not_found" and can_search and not searched:
        out.append("It says NOT FOUND without searching the team's documents. Search them with "
                   "search_documents first: they cover methods, data sources and plans.")
    return out


def ask_copilot(question: str, *, model, results: ResultsTools | None = None,
                library: Library | None = None, signals=None, model_name: str = "",
                recursion_limit: int = RECURSION_LIMIT, log_path: Path | None = LOG_PATH,
                conversation: Conversation | None = None, use_router: bool = False,
                repair: bool = True) -> CopilotAnswer:
    """Answer one question. If the code checks find problems (unknown keys, unverified numbers,
    misquotes, no citations, NOT FOUND without searching), the problems go back to the model
    once, and the revised answer is checked again and kept."""
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage
    from langgraph.errors import GraphRecursionError

    started = time.perf_counter()
    conversation = conversation if conversation is not None else Conversation()
    session = conversation.session
    if not session.questions or session.questions[-1] != question:
        session.questions.append(question)
    first_call = len(session.calls)
    before = set(session.evidence)

    route = None
    if use_router and conversation.turns == 0:  # follow-ups lean on context a router can't see
        route = route_question(model, question)
    repaired: list[str] = []
    if route == "out_of_scope":
        text, gave_up, state = OUT_OF_SCOPE, False, None
        check = _assess(text, gave_up, [], session)
    else:
        kinds = {"results": {"results", "signals"}, "documents": {"documents"}}.get(route)
        agent = create_agent(model, build_tools(session, results, library, signals, kinds),
                             system_prompt=SYSTEM_PROMPT)

        def run(messages):
            try:
                state = agent.invoke({"messages": messages}, config={"recursion_limit": recursion_limit})
                return state, _text_of(state["messages"][-1]), False
            except GraphRecursionError:
                return None, ("NOT FOUND. The copilot used too many steps without reaching an "
                              "answer."), True

        state, text, gave_up = run(conversation.recent(MEMORY_TURNS)
                                   + [{"role": "user", "content": question}])
        check = _assess(text, gave_up, session.calls[first_call:], session)
        can_search = library is not None and (kinds is None or "documents" in kinds)
        problems = _problems(check, session.calls[first_call:], can_search) if repair and state else []
        if problems:
            note = REPAIR_INTRO + "\n" + "\n".join(f"- {p}" for p in problems)
            try:
                second, second_text, second_gave_up = run(state["messages"] + [HumanMessage(note)])
            except Exception as error:  # noqa: BLE001  (a failed repair keeps the first answer)
                print(f"Repair round failed, keeping the first answer: {error!r}", file=sys.stderr)
                second = None
            if second is not None:
                state, text, gave_up = second, second_text, second_gave_up
                check = _assess(text, gave_up, session.calls[first_call:], session)
                repaired = problems
    if state is not None:
        conversation.messages = state["messages"]
    conversation.turns += 1

    calls = session.calls[first_call:]
    answer = CopilotAnswer(
        question=question, status=check.status, text=text,
        sources=[{"key": k, "kind": session.evidence[k].kind, "label": session.evidence[k].label}
                 for k in check.known],
        unknown_keys=check.unknown, unverified_numbers=check.unverified,
        tool_calls=calls, model=model_name,
        uncited=[{"key": k, "label": e.label} for k, e in session.evidence.items()
                 if k not in before and k not in check.known],
        data_notes=[{"key": k, "note": n} for k in check.known for n in session.evidence[k].notes],
        quote_failures=check.quote_failures, unquoted_citations=check.unquoted,
        turn=conversation.turns, route=route, seconds=round(time.perf_counter() - started, 1),
        repaired=repaired, misattributed=check.misattributed, leaked=check.leaked)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **answer_record(answer)}
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return answer


def ask_with_fallback(question: str, model_names: list[str], make_model, **kwargs) -> CopilotAnswer:
    """Try each model in turn, moving on only when one has used up its quota."""
    last_error = None
    for name in [m for m in model_names if m]:
        try:
            return ask_copilot(question, model=make_model(name), model_name=name, **kwargs)
        except Exception as error:  # noqa: BLE001  (only quota errors move on)
            if not is_quota_error(error):
                raise
            print(f"{name} is out of quota; trying the next model.", file=sys.stderr)
            last_error = error
    raise last_error if last_error else ValueError("No model to ask.")


# ------------------------------------------------------------------------ cli

def open_tools(db_path: Path, index_dir: Path, embeddings: str):
    """Results, signals and library from whatever is built. Returns (results, signals, library, con)."""
    from workbench import db
    from workbench.library import DEFAULT_CHUNKER
    from workbench.signal_tools import SignalTools

    results = signals = library = con = None
    if Path(db_path).exists():
        con = db.connect(db_path, read_only=True)
        try:
            results = ResultsTools(con)
        except ToolError as error:
            print(f"Results tools off: {error}", file=sys.stderr)
        try:
            signals = SignalTools(con)
        except ToolError:
            signals = None
    if (Path(index_dir) / "index_info.json").exists():
        library = Library(index_dir, embeddings, DEFAULT_CHUNKER)
    return results, signals, library, con


def main(argv: list[str] | None = None) -> int:
    from workbench import db
    from workbench.answer import DEFAULT_MODEL, make_model, model_problem
    from workbench.library import DEFAULT_EMBEDDINGS, INDEX_DIR

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--verbose", action="store_true", help="show each tool call")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--embeddings", default=os.environ.get("WORKBENCH_EMBEDDINGS", DEFAULT_EMBEDDINGS))
    parser.add_argument("--model", default=os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL))
    parser.add_argument("--fallback-model", default=os.environ.get("WORKBENCH_FALLBACK_MODEL"),
                        help="model to use when the first is out of quota")
    parser.add_argument("--router", action="store_true", default=os.environ.get("WORKBENCH_ROUTER") == "1",
                        help="sort the question first and give the agent only the tools it needs")
    args = parser.parse_args(argv)

    problem = model_problem(args.model)
    if problem:
        print(problem, file=sys.stderr)
        return 2

    results, signals, library, con = open_tools(args.db, args.index_dir, args.embeddings)
    if results is None and library is None:
        print("Nothing to answer from: build the results database or ingest documents first.",
              file=sys.stderr)
        return 2

    answer = ask_with_fallback(args.question, [args.model, args.fallback_model], make_model,
                               results=results, library=library, signals=signals,
                               use_router=args.router)
    print(answer.render(verbose=args.verbose))
    if con is not None:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
