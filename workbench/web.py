"""The workbench as a web page: ask the copilot, search the documents, browse results.

Run it from the project folder:
    export WORKBENCH_PASSWORD='a long passphrase'
    export WORKBENCH_MODEL=ollama:qwen3.5:9b
    uv run streamlit run workbench/web.py --server.address localhost

The page stays locked until a password of 12+ characters is set, and every visitor
must type it. Settings come from the same environment variables as the command line
(WORKBENCH_MODEL, WORKBENCH_EMBEDDINGS), plus WORKBENCH_DB and WORKBENCH_INDEX_DIR
to point at other data. On a host with a secrets file, `password = "..."` there
works too.
"""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
import time
from datetime import date
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

# `streamlit run workbench/web.py` puts workbench/ on the path, not the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workbench import answer as answer_mod  # noqa: E402  (after the path fix)
from workbench import copilot, db  # noqa: E402
from workbench.logstore import FILES, LogStore  # noqa: E402
from workbench.library import (DEFAULT_CHUNKER, DEFAULT_EMBEDDINGS, INDEX_DIR,  # noqa: E402
                               LIBRARY_DIR, SUPPORTED, Library)
from workbench.signal_tools import SignalTools  # noqa: E402
from workbench.tools import LEVEL_COLUMNS, ResultsTools, ToolError  # noqa: E402

MIN_PASSWORD = 12
WRONG_PASSWORD_DELAY = 2  # seconds; slows down guessing


# ---------------------------------------------------------------- settings

def _settings() -> dict:
    return {
        "db": Path(os.environ.get("WORKBENCH_DB", db.DEFAULT_DB)),
        "index": Path(os.environ.get("WORKBENCH_INDEX_DIR", INDEX_DIR)),
        "library_dir": Path(os.environ.get("WORKBENCH_LIBRARY_DIR", LIBRARY_DIR)),
        "embeddings": os.environ.get("WORKBENCH_EMBEDDINGS", DEFAULT_EMBEDDINGS),
        "model": os.environ.get("WORKBENCH_MODEL", answer_mod.DEFAULT_MODEL),
        "fallback": os.environ.get("WORKBENCH_FALLBACK_MODEL") or None,
        "router": os.environ.get("WORKBENCH_ROUTER", "").strip().lower() in {"1", "true", "yes", "on"},
    }


def _secrets_into_environment() -> None:
    """Copy plain top-level secrets (a cloud host's secrets box) into the environment, where the
    rest of the workbench reads its settings. Values already set in the environment win."""
    try:
        items = list(st.secrets.items())
    except Exception:  # no secrets file: settings come from the environment alone
        return
    for key, value in items:
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


def _expected_password() -> str | None:
    if os.environ.get("WORKBENCH_PASSWORD"):
        return os.environ["WORKBENCH_PASSWORD"]
    try:
        return st.secrets.get("password")
    except Exception:  # no secrets file at all
        return None


def unlocked() -> bool:
    """Show the password form until the right password is typed in this browser session."""
    expected = _expected_password()
    if not expected or len(expected) < MIN_PASSWORD:
        st.error(f"The page is locked: set WORKBENCH_PASSWORD to a passphrase of at least "
                 f"{MIN_PASSWORD} characters, then restart (see the README).")
        return False
    if st.session_state.get("unlocked"):
        return True
    _, middle, _ = st.columns([1, 2, 1])
    middle.header("Election Modelling Workbench")
    with middle.form("login"):
        typed = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if hmac.compare_digest(typed.encode(), expected.encode()):
                st.session_state["unlocked"] = True
                st.rerun()
            time.sleep(WRONG_PASSWORD_DELAY)
            st.error("Wrong password.")
    return False


# --------------------------------------------------------------- resources

@st.cache_resource
def _connection(path: str):
    return db.connect(path, read_only=True)


@st.cache_resource(show_spinner="Indexing the documents. This happens once, on the first start.")
def _library(index: str, embeddings: str, library_dir: str) -> Library:
    """Open the index, building it from the library folder if it is empty (a fresh cloud host)."""
    docs = Library(Path(index), embeddings, DEFAULT_CHUNKER)
    if docs.count() == 0 and _has_documents(Path(library_dir)):
        docs.ingest(Path(library_dir))
    return docs


def _has_documents(folder: Path) -> bool:
    return folder.is_dir() and any(p.suffix.lower() in SUPPORTED for p in folder.iterdir())


def data_tools(settings: dict) -> tuple[ResultsTools | None, SignalTools | None]:
    """Results and signal tools on one cursor per browser session: a DuckDB connection is not
    safe to share across threads."""
    if not settings["db"].exists():
        return None, None
    if st.session_state.get("tools_for") != str(settings["db"]):
        cursor = _connection(str(settings["db"])).cursor()
        try:
            results = ResultsTools(cursor)
        except ToolError as error:
            st.sidebar.warning(f"Results: {error}")
            results = None
        try:
            signals = SignalTools(cursor)
        except ToolError:
            signals = None
        st.session_state["tools"], st.session_state["tools_for"] = (results, signals), str(settings["db"])
    return st.session_state["tools"]


def library(settings: dict) -> Library | None:
    if not (settings["index"] / "index_info.json").exists() and not _has_documents(settings["library_dir"]):
        return None
    return _library(str(settings["index"]), settings["embeddings"], str(settings["library_dir"]))


@st.cache_resource
def _store(url: str | None, folder: str) -> LogStore:
    return LogStore(url, Path(folder))


def log_store() -> LogStore:
    """Questions, answers and feedback: in WORKBENCH_LOG_DB if set, else in data/logs/."""
    return _store(os.environ.get("WORKBENCH_LOG_DB") or None, str(copilot.LOG_PATH.parent))


@st.cache_data(ttl=30, show_spinner=False)
def _model_problem(spec: str) -> str | None:
    return answer_mod.model_problem(spec)


# ------------------------------------------------------------------ copilot

STEP_TEXT = {
    "list_contests": "Checking which races are loaded",
    "contest_results": "Looking up results",
    "winners_by_area": "Finding the winner in each area",
    "candidate_history": "Checking the candidate's races",
    "find_areas": "Checking place names",
    "candidate_swing": "Comparing two races",
    "calculate": "Calculating",
    "list_signals": "Checking the attention signals",
    "attention": "Reading Wikipedia attention",
    "search_documents": "Searching the documents",
}


def _step_text(tool: str, arguments: dict) -> str:
    detail = ", ".join(f"{k} {v}" for k, v in arguments.items() if k not in {"top_n", "k", "labels"})
    return f"{STEP_TEXT.get(tool, tool)}" + (f" ({detail})" if detail else "")


def _save_feedback(answer: copilot.CopilotAnswer, rating: int, settings: dict) -> None:
    log_store().add("feedback", {
        "rating": "up" if rating == 1 else "down", "question": answer.question,
        "answer": answer.text, "status": answer.status, "model": answer.model,
        "sources": [s["label"] for s in answer.sources]})


def show_answer(answer: copilot.CopilotAnswer, index: int | None = None, settings: dict | None = None) -> None:
    if answer.status == "unsupported":
        st.warning("This answer cites no tool result, so treat it as unsupported.")
    elif answer.status == "gave_up":
        st.warning("The copilot hit its step limit before finishing.")
    st.markdown(answer.text)
    if answer.repaired:
        st.caption("Revised once after the automatic checks found: " + " ".join(answer.repaired))
    if answer.unknown_keys:
        st.warning(f"Cites {', '.join(answer.unknown_keys)}, which no tool returned.")
    if answer.unverified_numbers:
        st.warning("These numbers appear in no tool result: " + ", ".join(answer.unverified_numbers))
    for wrong in answer.misattributed:
        st.warning(f"{wrong['number']} is not {wrong['said_of'].title()}'s figure: the data has it for "
                   f"{', '.join(wrong['belongs_to'])}.")
    for command in answer.leaked:
        st.warning(f"The answer contains a tool command instead of its result: {command}")
    for failure in answer.quote_failures:
        st.warning(f"This quote is not in {', '.join(failure['keys'])}: \"{failure['quote']}\"")
    if answer.data_notes:
        st.info("**Notes from the data** (added by code, whatever the answer says)\n\n"
                + "\n".join(f"- [{n['key']}] {n['note']}" for n in answer.data_notes))
    if answer.sources:
        st.caption("Sources: " + " · ".join(f"[{s['key']}] {s['label']}" for s in answer.sources))
    if index is not None:
        left, right = st.columns([1, 5])
        with left:
            rating = st.feedback("thumbs", key=f"feedback_{index}")
        right.caption(f"{answer.model} · {answer.seconds}s"
                      + (f" · {', '.join(answer.unquoted_citations)} cited without a quote"
                         if answer.unquoted_citations else ""))
        saved = st.session_state.setdefault("feedback_saved", {})
        if rating is not None and saved.get(index) != rating:
            _save_feedback(answer, rating, settings or {})
            saved[index] = rating
    with st.expander("How it got this answer"):
        for call in answer.tool_calls:
            tag = "refused" if call.get("refused") else (call.get("key") or ", ".join(call.get("keys", [])) or "-")
            st.code(f"{call['tool']}({json.dumps(call['arguments'], ensure_ascii=False)}) -> {tag}",
                    language=None, wrap_lines=True)
            if call.get("refused"):
                st.caption(f"Refused: {call['refused']}")
        if answer.uncited:
            st.caption("Returned but not cited: "
                       + " · ".join(f"[{e['key']}] {e['label']}" for e in answer.uncited))


def _failure_message(error: Exception) -> str:
    """A plain message for the page; the full error goes to the logs (the host's "Manage app")."""
    print(f"Model call failed: {error!r}", file=sys.stderr)
    text = f"{type(error).__name__} {error}"
    lowered = text.lower()
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in lowered:
        return ("The AI model's free quota is used up for the moment. Wait a minute and ask "
                "again; if it keeps happening, the daily limit is reached.")
    if "api key" in lowered or "api_key" in lowered or "PermissionDenied" in text or "401" in text:
        return ("The AI model refused the API key. Check GOOGLE_API_KEY in the app's secrets "
                "(or the key for whichever model WORKBENCH_MODEL names).")
    if "404" in text or "NOT_FOUND" in text:
        return (f"The AI model {os.environ.get('WORKBENCH_MODEL', '')!r} was not found. Set "
                "WORKBENCH_MODEL to another model, e.g. google_genai:gemini-3.8-flash.")
    return f"The model failed: {type(error).__name__}. Try again in a moment."


def ask_tab(settings: dict, results, docs, signals) -> None:
    st.caption("Ask about election results, Wikipedia attention or the team's documents. Follow-up "
               "questions work: it remembers the last few questions until you start a new "
               "conversation. Every answer cites its sources.")
    history = st.session_state.setdefault("history", [])
    memory = st.session_state.setdefault("conversation", copilot.Conversation())
    conversation = st.container()  # created first, so the question box stays below it
    with conversation:
        for index, item in enumerate(history):
            with st.chat_message("user"):
                st.markdown(item.question)
            with st.chat_message("assistant"):
                show_answer(item, index, settings)

    problem = _model_problem(settings["model"])
    if problem:
        st.error(problem)
    if results is None and docs is None:
        st.error("Nothing to answer from: build the results database or ingest documents first.")
    question = st.chat_input("e.g. Who led the 2022 presidential race in Cebu province?",
                             disabled=bool(problem) or (results is None and docs is None))
    if not question:
        return
    with conversation:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.status("Working on it...", expanded=True) as steps:
                page = get_script_run_ctx()

                def report(tool: str, args: dict) -> None:
                    # Tools run in LangGraph's worker threads; attach them to this page first.
                    if get_script_run_ctx() is None and page is not None:
                        add_script_run_ctx(threading.current_thread(), page)
                    steps.write(_step_text(tool, args))

                memory.session.on_call = report
                try:
                    answer = copilot.ask_with_fallback(
                        question, [settings["model"], settings["fallback"]], answer_mod.make_model,
                        results=results, library=docs, signals=signals, conversation=memory,
                        use_router=settings["router"], log_path=None)
                except Exception as error:  # the model server stopped mid-answer, say
                    steps.update(label="Failed", state="error", expanded=False)
                    st.error(_failure_message(error))
                    return
                finally:
                    memory.session.on_call = None
                steps.update(label=f"Done in {answer.seconds}s", state="complete", expanded=False)
            log_store().add("answer", copilot.answer_record(answer))
            show_answer(answer, len(history), settings)
    history.append(answer)


# ------------------------------------------------------------------ search

def search_tab(docs) -> None:
    st.caption("Search the document library directly. No AI is involved and nothing is generated.")
    if docs is None:
        st.info("No documents are indexed yet.")
        return
    left, mid, right = st.columns([4, 1, 1])
    query = left.text_input("Search for", key="search_query")
    country = mid.selectbox("Country", ["Any", "PH", "PK"], key="search_country")
    k = right.number_input("Passages", 1, 20, 6, key="search_k")
    if not query:
        return
    hits = docs.search(query, k=int(k), country=None if country == "Any" else country)
    if not hits:
        st.info("No documents match.")
    for hit in hits:
        meta = hit.metadata
        with st.expander(f"{hit.rank}. {hit.label()}", expanded=hit.rank <= 2):
            st.caption(f"{meta.get('file')} · {meta.get('country') or '-'} {meta.get('year') or ''}")
            st.markdown(hit.text)


# ---------------------------------------------------------------- attention

def attention_tab(signals: SignalTools | None) -> None:
    st.caption("Daily English Wikipedia pageviews: attention, not approval. No AI is involved.")
    if signals is None:
        st.info("No signals are loaded yet.")
        return
    catalogue = signals.list_signals().data
    labels = {f"{r.article.replace('_', ' ')} ({r.country}, {r.sub_index})": r.article
              for r in catalogue.itertuples(index=False)}
    c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
    chosen = c1.selectbox("Article", list(labels), key="a_article")
    article = labels[chosen]
    row = catalogue.set_index("article").loc[article]
    first, last = date.fromisoformat(row["first_date"]), date.fromisoformat(row["last_date"])
    start = c2.date_input("From", value=max(first, date(last.year - 1, last.month, 1)),
                          min_value=first, max_value=last, key="a_start")
    end = c3.date_input("To", value=last, min_value=first, max_value=last, key="a_end")
    period = c4.selectbox("By", ["auto", "day", "week", "month"], key="a_period")
    try:
        result = signals.attention(article, str(start), str(end), period)
    except ToolError as error:
        st.warning(str(error))
        return
    st.line_chart(result.data.set_index("period_start")["views"], y_label="views")
    for note in result.notes:
        st.caption(note)


# ------------------------------------------------------------------ results

def results_tab(results: ResultsTools | None) -> None:
    st.caption("Look up any race directly from the results database, to check a number "
               "the copilot gave.")
    if results is None:
        st.info("No results database is loaded yet.")
        return
    contests = results.list_contests().data
    years = sorted(contests["year"].unique().tolist(), reverse=True)
    c1, c2, c3 = st.columns(3)
    year = c1.selectbox("Year", years, key="r_year")
    positions = sorted(contests.loc[contests["year"] == year, "position"].tolist())
    position = c2.selectbox("Position", positions, key="r_position")
    level = c3.selectbox("Level", list(LEVEL_COLUMNS), key="r_level")
    provinces = [row[0] for row in results.con.execute(
        "SELECT DISTINCT province FROM results WHERE source_id = ? AND year = ? AND position = ? "
        "AND province IS NOT NULL AND is_geographic IS NOT FALSE ORDER BY 1",
        [results.source_id, year, position]).fetchall()]
    c4, c5, c6 = st.columns(3)
    province = c4.selectbox("Province (optional)", ["All"] + provinces, key="r_province")
    city = c5.text_input("City or town (optional)", key="r_city")
    top_n = c6.number_input("Candidates per area", 1, 100, 10, key="r_top_n")
    try:
        result = results.contest_results(int(year), position, level=level,
                                         province=None if province == "All" else province,
                                         city=city or None, top_n=int(top_n))
    except ToolError as error:
        st.warning(str(error))
        return
    counts = {c: st.column_config.NumberColumn(format="localized")  # 1,546,684 not 1546684
              for c in ("votes", "race_total_votes") if c in result.data.columns}
    st.dataframe(result.data, hide_index=True, width="stretch", column_config=counts)
    for note in result.notes:
        st.caption(note)
    if result.provenance:
        st.caption("From " + ", ".join(p.get("file_name", "?") for p in result.provenance))


# --------------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="Election Modelling Workbench", layout="wide")
    _secrets_into_environment()
    if not unlocked():
        return
    settings = _settings()
    (results, signals), docs = data_tools(settings), library(settings)
    with st.sidebar:
        st.subheader("Workbench")
        st.write("Results database:", "loaded" if results else "missing")
        st.write("Documents:", f"{docs.count():,} passages" if docs else "missing")
        st.write("Attention signals:", "loaded" if signals else "missing")
        st.write("AI model:", f"`{settings['model']}`")
        if settings["fallback"]:
            st.write("Fallback:", f"`{settings['fallback']}`")
        if st.button("New conversation"):
            for key in ("conversation", "history", "feedback_saved"):
                st.session_state.pop(key, None)
            st.rerun()
        store = log_store()
        st.caption(f"Logs: {store.describe()}")
        for kind, label in (("answer", "questions and answers"), ("feedback", "feedback")):
            st.download_button(f"Download {label}", lambda kind=kind: store.export(kind),
                               file_name=FILES[kind], mime="application/jsonl", key=f"download_{kind}")
        if st.button("Lock"):
            st.session_state.clear()
            st.rerun()
    st.title("Election Modelling Workbench")
    ask, search, browse, attention = st.tabs(["Ask", "Search documents", "Results", "Attention"])
    with ask:
        ask_tab(settings, results, docs, signals)
    with search:
        search_tab(docs)
    with browse:
        results_tab(results)
    with attention:
        attention_tab(signals)


main()
