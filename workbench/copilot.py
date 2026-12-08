"""The copilot: an agent that answers questions with the results tools and the document library.

It is a LangGraph agent (LangChain's create_agent) with six tools: the five query
tools over the results database and a search over the document library. Every tool
result gets a key, T1, T2... for results and D1, D2... for document excerpts, and the
model must cite those keys.

The rules in the prompt are also checked in code after the model answers:
- every cited key must exist in this conversation,
- an answer with no valid citation is marked "unsupported",
- every number of 100 or more, and every decimal, must appear in a tool result,
  the question or a tool's arguments; others are listed as unverified.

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
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from workbench.library import ROOT, Library
from workbench.tools import ResultsTools, ToolError

LOG_PATH = ROOT / "data" / "logs" / "copilot_log.jsonl"
MAX_ROWS = 40           # rows per tool result the model sees
RECURSION_LIMIT = 24    # agent steps before giving up (about 11 tool calls)

SYSTEM_PROMPT = """You are the copilot of an election modelling team's workbench.

Tools:
- Results tools read a database of Philippine election results: votes per candidate per city or
  municipality, 2007 to 2025. Each result comes with notes on coverage and how to read it.
- search_documents searches the team's document library: rules, methods, plans and write-ups.

Rules:
1. Every number in your answer must appear in a tool result from this conversation. Copy it as
   written. Do not round, add, subtract or calculate new numbers. If the question needs a
   calculation no tool performs, give the tool's figures and say the calculation is not done here.
2. Cite every fact. Each tool result starts with a key such as T1 (results) or D3 (a document
   excerpt). Put the key in square brackets after the fact it supports, like [T1] or [D3].
3. If the tools do not answer the question, start your reply with NOT FOUND and say what is missing.
4. Check names before filtering: use find_areas for places and list_contests for years and
   positions. Positions are in capitals, for example PRESIDENT, SENATOR, GOVERNOR.
5. Read the notes that come back with each result (coverage gaps, overseas votes, multi-seat
   races) and mention any that change the meaning of the answer.
6. Be brief: a few sentences or a short table."""

Level = Literal["national", "region", "province", "district", "city"]


# ------------------------------------------------------------------- evidence

@dataclass
class Evidence:
    key: str
    kind: str        # "results" or "document"
    tool: str
    arguments: dict
    label: str
    text: str        # exactly what the model saw, used for the number check
    notes: list[str] = field(default_factory=list)  # the tool's caveats, shown to the user


class Session:
    """Keys every tool result so the answer's citations can be checked afterwards."""

    def __init__(self):
        self.evidence: dict[str, Evidence] = {}
        self.calls: list[dict] = []
        self._by_chunk: dict[str, str] = {}
        self._counts = {"T": 0, "D": 0}

    def _next(self, prefix: str) -> str:
        self._counts[prefix] += 1
        return f"{prefix}{self._counts[prefix]}"

    def add_result(self, tool: str, arguments: dict, label: str, text: str,
                   notes: list[str] | None = None) -> str:
        key = self._next("T")
        self.evidence[key] = Evidence(key, "results", tool, arguments, label, text, notes or [])
        return key

    def add_excerpt(self, chunk_id: str, arguments: dict, label: str, text: str) -> str:
        if chunk_id in self._by_chunk:  # the same passage keeps the same key
            return self._by_chunk[chunk_id]
        key = self._next("D")
        self._by_chunk[chunk_id] = key
        self.evidence[key] = Evidence(key, "document", "search_documents", arguments, label, text)
        return key


# ---------------------------------------------------------------------- tools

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


class CandidateHistoryArgs(BaseModel):
    last_name: str = Field(description="Candidate's last name")
    first_name: str | None = Field(None, description="Start of the first name, to narrow it down")


class FindAreasArgs(BaseModel):
    query: str = Field(description="Part of a region, province or city name")
    year: int | None = Field(None, description="Only areas present in this year")


class SearchDocumentsArgs(BaseModel):
    query: str = Field(description="What to look for, in plain words")
    country: str | None = Field(None, description="Country code, e.g. PH or PK")
    doc_type: str | None = Field(None, description="Document type from the catalog, e.g. law, plan")
    year_from: int | None = Field(None, description="Earliest document year")
    year_to: int | None = Field(None, description="Latest document year")
    k: int = Field(5, description="Number of excerpts to return")


def _compact(arguments: dict) -> dict:
    return {k: v for k, v in arguments.items() if v is not None}


def build_tools(session: Session, results: ResultsTools | None, library: Library | None) -> list:
    from langchain_core.tools import StructuredTool

    tools = []
    if results is not None:
        specs = [
            ("list_contests", results.list_contests, ListContestsArgs),
            ("contest_results", results.contest_results, ContestResultsArgs),
            ("winners_by_area", results.winners_by_area, WinnersArgs),
            ("candidate_history", results.candidate_history, CandidateHistoryArgs),
            ("find_areas", results.find_areas, FindAreasArgs),
        ]
        for name, method, schema in specs:
            tools.append(StructuredTool.from_function(
                _results_runner(session, name, method), name=name,
                description=inspect.getdoc(method), args_schema=schema))

    if library is not None:
        def search_documents(**arguments) -> str:
            arguments = _compact(arguments)
            session.calls.append({"tool": "search_documents", "arguments": dict(arguments)})  # a copy: pops below
            query, k = arguments.pop("query"), arguments.pop("k", 5)
            hits = library.search(query, k=k, **arguments)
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


def _results_runner(session: Session, name: str, method):
    def run(**arguments) -> str:
        arguments = _compact(arguments)
        session.calls.append({"tool": name, "arguments": arguments})
        try:
            result = method(**arguments)
        except ToolError as error:
            session.calls[-1]["refused"] = str(error)
            return f"Tool refused (no key, nothing to cite): {error}"
        payload = result.to_dict(max_rows=MAX_ROWS)
        if payload["truncated"]:
            payload["notes"] = [f"Only the first {MAX_ROWS} of {payload['row_count']} rows are shown. "
                                "Do not describe the rest; narrow with region, province or top_n "
                                "and call again."] + payload["notes"]
        text = json.dumps({k: payload[k] for k in ("row_count", "truncated", "rows", "notes")},
                          default=str, ensure_ascii=False)
        source = result.provenance[0]["file_name"] if result.provenance else "results database"
        label = f"{name}({', '.join(f'{k}={v}' for k, v in arguments.items())}) from {source}"
        caveats = [n for n in result.notes if not n.startswith("Filtered to")]  # those repeat the arguments
        key = session.add_result(name, arguments, label, text, caveats)
        session.calls[-1]["key"] = key
        return f"Result key: {key}\n{text}"
    return run


# --------------------------------------------------------------------- checks

_BRACKETS = re.compile(r"\[([^\]]+)\]")
_KEY = re.compile(r"^[TD]\d+$")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def cited_keys(text: str) -> list[str]:
    keys = []
    for group in _BRACKETS.findall(text):
        for part in re.split(r"[,;\s]+", group):
            if _KEY.match(part.strip()) and part.strip() not in keys:
                keys.append(part.strip())
    return keys


def _numbers(text: str) -> set[str]:
    found = set()
    for raw in _NUMBER.findall(text):
        value = raw.replace(",", "").rstrip(".")
        if "." in value:
            value = value.rstrip("0").rstrip(".") if value.count(".") == 1 else value
        found.add(value)
    return found


def unverified_numbers(answer: str, allowed_text: str) -> list[str]:
    """Numbers in the answer (100 or more, or with decimals) that no tool result contains."""
    stripped = _BRACKETS.sub(" ", answer)  # citation keys are not numbers
    allowed = _numbers(allowed_text)
    out = []
    for value in sorted(_numbers(stripped)):
        is_decimal = "." in value
        if not is_decimal and int(value) < 100:
            continue  # ranks, seat counts and other small numbers are not checked
        if value not in allowed:
            out.append(value)
    return out


# --------------------------------------------------------------------- answer

@dataclass
class CopilotAnswer:
    question: str
    status: str  # answered, not_found, unsupported, gave_up
    text: str
    sources: list[dict] = field(default_factory=list)
    unknown_keys: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    model: str = ""
    uncited: list[dict] = field(default_factory=list)  # evidence returned but not cited
    data_notes: list[dict] = field(default_factory=list)  # caveats on the cited results

    def render(self, verbose: bool = False) -> str:
        lines = []
        if verbose and self.tool_calls:
            lines.append("Tool calls:")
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
        if self.unknown_keys:
            lines.append(f"\nWarning: cites {self.unknown_keys}, which no tool returned.")
        if self.unverified_numbers:
            lines.append(f"Warning: these numbers appear in no tool result: {', '.join(self.unverified_numbers)}")
        if self.sources:
            lines.append("\nSources:")
            for source in self.sources:
                lines.append(f"  [{source['key']}] {source['label']}")
        if self.data_notes:
            lines.append("\nNotes from the data (added by code, whatever the answer says):")
            lines.extend(f"  [{n['key']}] {n['note']}" for n in self.data_notes)
        return "\n".join(lines).strip()


def _text_of(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    return "".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()


def ask_copilot(question: str, *, model, results: ResultsTools | None = None,
                library: Library | None = None, model_name: str = "",
                recursion_limit: int = RECURSION_LIMIT, log_path: Path | None = LOG_PATH) -> CopilotAnswer:
    from langchain.agents import create_agent
    from langgraph.errors import GraphRecursionError

    session = Session()
    agent = create_agent(model, build_tools(session, results, library), system_prompt=SYSTEM_PROMPT)
    try:
        state = agent.invoke({"messages": [{"role": "user", "content": question}]},
                             config={"recursion_limit": recursion_limit})
        text = _text_of(state["messages"][-1])
        gave_up = False
    except GraphRecursionError:
        text, gave_up = "NOT FOUND. The copilot used too many steps without reaching an answer.", True

    keys = cited_keys(text)
    known = [k for k in keys if k in session.evidence]
    sources = [{"key": k, "kind": session.evidence[k].kind, "label": session.evidence[k].label}
               for k in known]
    allowed = "\n".join([question] + [e.text for e in session.evidence.values()]
                        + [json.dumps(c["arguments"], default=str) for c in session.calls])
    if gave_up:
        status = "gave_up"
    elif text.upper().startswith("NOT FOUND"):
        status = "not_found"
    else:
        status = "answered" if known else "unsupported"

    answer = CopilotAnswer(
        question=question, status=status, text=text, sources=sources,
        unknown_keys=[k for k in keys if k not in session.evidence],
        unverified_numbers=[] if status == "not_found" else unverified_numbers(text, allowed),
        tool_calls=session.calls, model=model_name,
        uncited=[{"key": k, "label": e.label} for k, e in session.evidence.items() if k not in known],
        data_notes=[{"key": k, "note": n} for k in known for n in session.evidence[k].notes])
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **asdict(answer)}
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return answer


# ------------------------------------------------------------------------ cli

def main(argv: list[str] | None = None) -> int:
    from workbench import db
    from workbench.answer import DEFAULT_MODEL, make_model, model_problem
    from workbench.library import DEFAULT_CHUNKER, DEFAULT_EMBEDDINGS, INDEX_DIR

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--verbose", action="store_true", help="show each tool call")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--embeddings", default=os.environ.get("WORKBENCH_EMBEDDINGS", DEFAULT_EMBEDDINGS))
    parser.add_argument("--model", default=os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL))
    args = parser.parse_args(argv)

    problem = model_problem(args.model)
    if problem:
        print(problem, file=sys.stderr)
        return 2

    results = library = None
    con = None
    if args.db.exists():
        con = db.connect(args.db, read_only=True)
        try:
            results = ResultsTools(con)
        except ToolError as error:
            print(f"Results tools off: {error}", file=sys.stderr)
    if (args.index_dir / "index_info.json").exists():
        library = Library(args.index_dir, args.embeddings, DEFAULT_CHUNKER)
    if results is None and library is None:
        print("Nothing to answer from: build the results database or ingest documents first.",
              file=sys.stderr)
        return 2

    answer = ask_copilot(args.question, model=make_model(args.model), results=results,
                         library=library, model_name=args.model)
    print(answer.render(verbose=args.verbose))
    if con is not None:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
