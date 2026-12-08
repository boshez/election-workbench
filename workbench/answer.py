"""Answer a question from the library, with citations, or say it is not there.

The model only sees the numbered excerpts that search returned, and must cite
them. After it replies, the code checks the citations itself: numbers that point
to no excerpt are flagged, an answer with no valid citation is marked
"unsupported", and sentences without a citation are counted.

The chat model is set by WORKBENCH_MODEL (default below), so the provider can be
swapped without code changes, e.g. "anthropic:claude-haiku-5-5" for lower cost,
"ollama:qwen3.5:9b" for a free model that runs on the Mac itself, or
"google_genai:gemini-3.5-flash-lite" for Google's free tier when the page runs online.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from workbench.library import ROOT, Hit, Library

DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"
LOCAL_MODEL = "ollama:qwen3.5:9b"  # free, runs on the Mac; see the README
CLOUD_MODEL = "google_genai:gemini-3.5-flash-lite"  # free tier: about 500 requests a day
MAX_ANSWER_TOKENS = 800
THINKING_TOKENS = 4096
OLLAMA_NUM_CTX = 16384
LOG_PATH = ROOT / "data" / "logs" / "ask_log.jsonl"

SYSTEM = """You answer questions for an election modelling team, using ONLY the numbered excerpts below the question.

Rules:
- End every sentence that states a fact with the number of the excerpt it comes from, like [2] or [1][3].
- If the excerpts do not answer the question, reply with exactly NOT FOUND, then one sentence on what is missing.
- Do not use outside knowledge, and do not calculate new numbers. Quote figures as the excerpts write them.
- If excerpts disagree, say so and cite both.
- At most five sentences."""

HUMAN = """Question: {question}

Excerpts:
{excerpts}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
_CITATION = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Answer:
    question: str
    status: str  # answered, not_found, unsupported, no_documents
    text: str
    sources: list[dict] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    uncited_sentences: int = 0
    model: str = ""
    filters: dict = field(default_factory=dict)

    def render(self) -> str:
        lines = [self.text, ""]
        if self.status == "unsupported":
            lines.insert(0, "WARNING: the model's answer cites none of the excerpts, so treat it as unsupported.\n")
        if self.invalid_citations:
            lines.append(f"Warning: citations {self.invalid_citations} point to no excerpt.")
        if self.uncited_sentences:
            lines.append(f"Warning: {self.uncited_sentences} sentence(s) carry no citation.")
        if self.sources:
            lines.append("Sources:")
            for s in self.sources:
                url = f" {s['source_url']}" if s.get("source_url") else ""
                lines.append(f"  [{s['n']}] {s['label']} ({s['file']}){url}")
        return "\n".join(lines).strip()


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def make_model(spec: str | None = None) -> BaseChatModel:
    """Build the chat model named by spec, e.g. "anthropic:claude-sonnet-5-5" or "ollama:qwen3.5:9b".

    Local Ollama models get settings Ollama would otherwise choose on its own:
    - num_ctx: Ollama's default window (4k tokens on most laptops) silently cuts
      the start of longer prompts, which is where the rules and tool list sit.
    - reasoning: off unless WORKBENCH_THINK=1. Left unset, a thinking model's
      notes would land inside the answer text and confuse the citation checks.
    - num_predict: Ollama ignores max_tokens, so the length cap goes here; thinking
      needs more room because its notes count against the cap.

    Gemini models think before answering and the thinking counts against the output
    cap, so they get the larger cap, and fewer retries so a used-up free quota fails
    in seconds instead of minutes.
    """
    from langchain.chat_models import init_chat_model

    spec = spec or os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL)
    if spec.startswith("ollama:"):
        think = _flag("WORKBENCH_THINK")
        return init_chat_model(
            spec,
            num_ctx=int(os.environ.get("WORKBENCH_NUM_CTX", OLLAMA_NUM_CTX)),
            num_predict=THINKING_TOKENS if think else MAX_ANSWER_TOKENS,
            reasoning=think,
        )
    if spec.startswith("google_genai:"):
        return init_chat_model(spec, max_tokens=THINKING_TOKENS, max_retries=2)
    return init_chat_model(spec, max_tokens=MAX_ANSWER_TOKENS)


def model_problem(spec: str) -> str | None:
    """Say what stops this model from running (no key, Ollama closed, model not pulled), or None."""
    if spec.startswith("anthropic"):
        if "ANTHROPIC_API_KEY" in os.environ:
            return None
        return ("Set ANTHROPIC_API_KEY first, or use the free local model:\n"
                f"  export WORKBENCH_MODEL={LOCAL_MODEL}\n(see \"Running without an API key\" in the README)")
    if spec.startswith("google_genai:"):
        if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            return None
        return "Set GOOGLE_API_KEY to a Gemini API key (free from https://aistudio.google.com/apikey)."
    if not spec.startswith("ollama:"):
        return None  # other providers check their own keys
    import httpx
    import ollama

    name = spec.split(":", 1)[1]
    wanted = name if ":" in name else f"{name}:latest"
    try:
        listed = ollama.Client().list()
    except (ConnectionError, httpx.HTTPError):
        return "Ollama isn't running. Open the Ollama app (or run `ollama serve`) and try again."
    if wanted not in {m.model for m in listed.models}:
        return f"{name} isn't downloaded yet. Run: ollama pull {name}"
    return None


def format_excerpts(hits: list[Hit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, start=1):
        meta = hit.metadata
        where = ", ".join(str(x) for x in [meta.get("country"), meta.get("year") or None] if x)
        blocks.append(f"[{n}] {hit.label()}" + (f" ({where})" if where else "") + f"\n{hit.text.strip()}")
    return "\n\n".join(blocks)


def check_citations(text: str, n_excerpts: int) -> tuple[list[int], list[int], int]:
    """(valid citation numbers, invalid ones, sentences with no citation)."""
    cited = sorted({int(n) for n in _CITATION.findall(text)})
    valid = [n for n in cited if 1 <= n <= n_excerpts]
    invalid = [n for n in cited if n not in valid]
    sentences = [s for s in _SENTENCE.split(text.strip()) if len(s.split()) > 3]
    uncited = sum(1 for s in sentences if not _CITATION.search(s))
    return valid, invalid, uncited


def ask(library: Library, question: str, *, model: BaseChatModel | None = None,
        model_name: str | None = None, k: int = 6, log_path: Path | None = LOG_PATH,
        **filters) -> Answer:
    hits = library.search(question, k=k, **filters)
    used_filters = {key: value for key, value in filters.items() if value is not None}
    if not hits:
        answer = Answer(question, "no_documents",
                        "NOT FOUND. No documents in the library match these filters.",
                        filters=used_filters)
        _log(answer, hits, log_path)
        return answer

    model = model or make_model(model_name)
    name = model_name or os.environ.get("WORKBENCH_MODEL", DEFAULT_MODEL)
    reply = model.invoke(PROMPT.format_messages(question=question, excerpts=format_excerpts(hits)))
    text = reply.content if isinstance(reply.content, str) else "".join(
        part.get("text", "") for part in reply.content if isinstance(part, dict))
    text = text.strip()

    if text.upper().startswith("NOT FOUND"):
        answer = Answer(question, "not_found", text, model=name, filters=used_filters)
    else:
        valid, invalid, uncited = check_citations(text, len(hits))
        sources = [{"n": n, "label": hits[n - 1].label(), "file": hits[n - 1].metadata.get("file"),
                    "page": hits[n - 1].metadata.get("page"),
                    "source_url": hits[n - 1].metadata.get("source_url", ""),
                    "chunk_id": hits[n - 1].chunk_id} for n in valid]
        answer = Answer(question, "answered" if valid else "unsupported", text, sources,
                        invalid, uncited, name, used_filters)
    _log(answer, hits, log_path)
    return answer


def _log(answer: Answer, hits: list[Hit], log_path: Path | None) -> None:
    """One JSON line per question: what was asked, what was retrieved, what came back."""
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **asdict(answer),
              "retrieved": [h.chunk_id for h in hits]}
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
