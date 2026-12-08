"""Headless tests for the web page with Streamlit's AppTest: no browser, no model server.

The results database is the synthetic one from conftest.py (made-up names), a scripted
model plays the AI, and the copilot's log goes to a temporary file.
"""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from workbench import answer as answer_mod
from workbench import copilot
from workbench.library import Library

APP = str(Path(__file__).resolve().parents[1] / "workbench" / "web.py")
PASSWORD = "correct horse battery"
TIMEOUT = 60


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c_{name}",
                                              "type": "tool_call"}])


@pytest.fixture
def env(monkeypatch, tmp_path, loaded):
    loaded.close()  # the page opens the database read-only, which needs the writer closed
    monkeypatch.setenv("WORKBENCH_DB", str(tmp_path / "test.duckdb"))
    monkeypatch.setenv("WORKBENCH_INDEX_DIR", str(tmp_path / "no-index"))
    monkeypatch.setenv("WORKBENCH_LIBRARY_DIR", str(tmp_path / "no-library"))  # not the real documents
    monkeypatch.setenv("WORKBENCH_EMBEDDINGS", "fake")
    monkeypatch.setenv("WORKBENCH_MODEL", "scripted:test")
    monkeypatch.setenv("WORKBENCH_PASSWORD", PASSWORD)
    monkeypatch.setattr(copilot, "LOG_PATH", tmp_path / "copilot_log.jsonl")
    return tmp_path


def opened() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["unlocked"] = True
    return at.run()


# ----------------------------------------------------------------- password

def test_page_stays_locked_without_a_strong_password(env, monkeypatch):
    monkeypatch.setenv("WORKBENCH_PASSWORD", "short")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert "locked" in at.error[0].value
    assert not at.tabs and not at.text_input


def test_wrong_password_keeps_it_locked_and_the_right_one_opens(env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.tabs
    at.text_input[0].set_value("not the password")
    at.button[0].click().run()
    assert any("Wrong password" in e.value for e in at.error)
    assert not at.tabs
    at.text_input[0].set_value(PASSWORD)
    at.button[0].click().run()
    assert [t.label for t in at.tabs] == ["Ask", "Search documents", "Results", "Attention"]


def test_lock_button_locks_again(env):
    at = opened()
    next(b for b in at.button if b.label == "Lock").click().run()
    assert not at.tabs


# ------------------------------------------------------------------ results

def test_results_tab_looks_up_a_race(env):
    at = opened()
    at.selectbox(key="r_year").set_value(2022).run()
    at.selectbox(key="r_position").set_value("PRESIDENT").run()
    at.selectbox(key="r_level").set_value("province").run()
    table = at.dataframe[0].value
    cebu = table[table["province"] == "CEBU"].set_index("candidate")
    assert cebu.loc["ALPHA, ANA", "votes"] == 700


def test_results_tab_explains_a_refused_lookup(env):
    at = opened()
    at.selectbox(key="r_year").set_value(2022).run()
    at.selectbox(key="r_position").set_value("GOVERNOR").run()
    at.selectbox(key="r_level").set_value("national").run()
    assert any("decided at province level" in w.value for w in at.warning)


# ------------------------------------------------------------------ copilot

def test_question_shows_the_answer_its_caveats_and_sources(env, monkeypatch):
    monkeypatch.setattr(answer_mod, "make_model", lambda spec=None: ScriptedModel(messages=iter([
        call("contest_results", year=2019, position="SENATOR", top_n=3),
        AIMessage(content="DELTA, DINA topped the 2019 Senate race [T1]."),
    ])))
    at = opened()
    at.chat_input[0].set_value("Who topped the 2019 Senate race?").run()
    assert any("DELTA, DINA topped" in m.value for m in at.markdown)
    assert any("fills several seats" in i.value for i in at.info)
    assert any("Sources: [T1] contest_results" in c.value for c in at.caption)
    assert (env / "copilot_log.jsonl").exists()


def test_a_model_that_is_not_ready_disables_the_question_box(env, monkeypatch):
    monkeypatch.setenv("WORKBENCH_MODEL", "anthropic:claude-sonnet-5-5")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = opened()
    assert any("ANTHROPIC_API_KEY" in e.value for e in at.error)
    assert at.chat_input[0].disabled


# ------------------------------------------------------------------- search

def test_search_tab_finds_passages(env, monkeypatch):
    folder = env / "library"
    folder.mkdir()
    (folder / "rules.md").write_text("# Testland rules\n\n## Senate\n\n"
                                     "Each voter may vote for up to 12 senators.\n")
    Library(env / "index", embeddings="fake").ingest(folder)
    monkeypatch.setenv("WORKBENCH_INDEX_DIR", str(env / "index"))
    at = opened()
    at.text_input(key="search_query").input("senators").run()
    assert any("Senate" in e.label for e in at.expander)


def test_page_imports_when_run_the_way_streamlit_runs_it(tmp_path):
    """`streamlit run` puts workbench/ on the path, not the project folder; the page must still
    find the workbench package. Run it as a plain script from another folder to check."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("WORKBENCH_")}
    env.pop("PYTHONPATH", None)
    done = subprocess.run([sys.executable, APP], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_first_start_builds_the_index_from_the_library_folder(env, monkeypatch):
    """A fresh cloud host has the documents but no index: the page builds it once."""
    folder = env / "docs"
    folder.mkdir()
    (folder / "rules.md").write_text("# Testland rules\n\n## Canvass\n\n"
                                     "Resolution No. 9999 sets the canvass timeline.\n")
    monkeypatch.setenv("WORKBENCH_LIBRARY_DIR", str(folder))
    monkeypatch.setenv("WORKBENCH_INDEX_DIR", str(env / "fresh-index"))
    at = opened()
    assert (env / "fresh-index" / "index_info.json").exists()
    at.text_input(key="search_query").input("canvass timeline").run()
    assert any("Canvass" in e.label for e in at.expander)


@pytest.mark.parametrize("error, message", [
    ("429 RESOURCE_EXHAUSTED: quota exceeded for this model", "free quota is used up"),
    ("400 API key not valid. Please pass a valid API key.", "refused the API key"),
    ("404 NOT_FOUND: models/gemini-9 is not found", "was not found"),
    ("connection reset", "Try again in a moment"),
])
def test_model_failures_get_plain_messages(env, monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise RuntimeError(error)
    monkeypatch.setattr(copilot, "ask_copilot", fail)
    monkeypatch.setattr(answer_mod, "make_model", lambda spec=None: None)
    at = opened()
    at.chat_input[0].set_value("Who won?").run()
    assert any(message in e.value for e in at.error)


def test_settings_can_come_from_the_hosts_secrets_box(env, monkeypatch):
    """On Streamlit Community Cloud the password and model arrive as secrets, not exports."""
    monkeypatch.delenv("WORKBENCH_PASSWORD")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.secrets["WORKBENCH_PASSWORD"] = PASSWORD
    at.run()
    assert not at.error  # not locked for want of a password
    at.text_input[0].set_value(PASSWORD)
    at.button[0].click().run()
    assert [t.label for t in at.tabs] == ["Ask", "Search documents", "Results", "Attention"]


# ------------------------------------------------- follow-ups, steps, feedback

def _script(*replies):
    queue = iter(replies)
    return lambda spec=None: ScriptedModel(messages=iter(next(queue)))


def _walk(node):
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        for child in children.values():
            yield from _walk(child)


def test_follow_ups_use_earlier_results_until_a_new_conversation(env, monkeypatch):
    monkeypatch.setattr(answer_mod, "make_model", _script(
        [call("contest_results", year=2022, position="PRESIDENT", top_n=2),
         AIMessage(content="Ana Alpha led with 1,240 votes [T1].")],
        [AIMessage(content="Ben Bravo was second with 980 votes [T1].")]))
    at = opened()
    at.chat_input[0].set_value("Who led in 2022?").run()
    at.chat_input[0].set_value("And who came second?").run()
    texts = [m.value for m in at.markdown]
    assert "Ben Bravo was second with 980 votes [T1]." in texts
    assert not any("numbers appear in no tool result" in w.value for w in at.warning)
    next(b for b in at.button if b.label == "New conversation").click().run()
    assert not [e for e in _walk(at.main) if getattr(e, "type", "") == "chat_message"]


def test_steps_show_live_and_feedback_is_saved(env, monkeypatch):
    monkeypatch.setattr(answer_mod, "make_model", _script(
        [call("contest_results", year=2022, position="PRESIDENT", top_n=1),
         AIMessage(content="Ana Alpha led [T1].")]))
    at = opened()
    at.chat_input[0].set_value("Who led in 2022?").run()
    status = next(e for e in _walk(at.main) if getattr(e, "type", "") == "status")
    assert any("Looking up results" in getattr(e, "value", "") for e in _walk(status))
    at.feedback[0].set_value(1).run()
    saved = (env / "feedback.jsonl").read_text()
    assert '"rating": "up"' in saved and "Ana Alpha led" in saved


def test_attention_tab_charts_a_signal(env, monkeypatch):
    import pandas as pd
    from workbench import db
    days = pd.date_range("2022-04-01", "2022-06-30")
    path = env / "pageviews.csv"
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "project": "en.wikipedia", "article": "Ana_Alpha",
                  "country": "PH", "sub_index": "attention", "views": range(len(days)),
                  "pulled_at": "2026-12-08T00:00:00Z"}).to_csv(path, index=False)
    con = db.connect(env / "test.duckdb")
    db.load_pageviews(con, path)
    con.close()
    at = opened()
    captions = [c.value for c in at.tabs[3].caption]
    assert any(c.startswith("Peak") for c in captions)


def test_answers_and_feedback_go_to_the_log_database_when_set(env, monkeypatch):
    from workbench.logstore import LogStore
    url = f"sqlite:///{env / 'logs.db'}"
    monkeypatch.setenv("WORKBENCH_LOG_DB", url)
    monkeypatch.setattr(answer_mod, "make_model", _script(
        [call("contest_results", year=2022, position="PRESIDENT", top_n=1),
         AIMessage(content="Ana Alpha led [T1].")]))
    at = opened()
    at.chat_input[0].set_value("Who led in 2022?").run()
    at.feedback[0].set_value(0).run()
    store = LogStore(url, env / "unused")
    assert store.count("answer") == 1 and store.count("feedback") == 1
    assert not (env / "copilot_log.jsonl").exists()
    assert any("database" in c.value for c in at.sidebar.caption)
