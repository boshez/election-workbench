"""Offline tests for the copilot agent: a scripted model plays the AI, the tools are real.

The results database is the synthetic one from conftest.py (made-up names), and the
library holds one invented document.
"""

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from workbench.copilot import ask_copilot, cited_keys, unverified_numbers
from workbench.library import Library
from workbench.tools import ResultsTools


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of messages; accepts tools so the agent can bind them."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c_{name}",
                                              "type": "tool_call"}])


def script(*messages):
    return ScriptedModel(messages=iter(messages))


@pytest.fixture
def results(loaded):
    return ResultsTools(loaded)


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "library"
    folder.mkdir()
    (folder / "rules.md").write_text(
        "# Testland rules\n\n## Senate\n\nEach voter may vote for up to 12 senators.\n\n"
        "## Canvass\n\nResolution No. 9999 sets the canvass timeline.\n")
    lib = Library(tmp_path / "index", embeddings="fake")
    lib.ingest(folder)
    return lib


def ask(question, model, results=None, library=None, **kwargs):
    return ask_copilot(question, model=model, results=results, library=library,
                       model_name="scripted", log_path=None, **kwargs)


# --------------------------------------------------------------------- checks

def test_cited_keys_reads_single_and_grouped_citations():
    assert cited_keys("Votes rose [T1]. Rules say so [D2, D3][T1]. Not a key [note].") == ["T1", "D2", "D3"]


def test_number_check_ignores_small_numbers_and_formatting():
    allowed = '{"votes": 31528888, "share_pct": 58.78, "year": 2022}'
    answer = "In 2022 the leader had 31,528,888 votes (58.78%) and ranked 1 of 10 [T1]."
    assert unverified_numbers(answer, allowed) == []
    assert unverified_numbers("He had 31,600,000 votes, about 58.8% [T1].", allowed) == ["31600000", "58.8"]


# ---------------------------------------------------------------------- agent

def test_results_answer_is_cited_and_its_numbers_verified(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT"),
                   AIMessage(content="ALPHA, ANA led with 1,240 votes, 52.77% of the total [T1]."))
    answer = ask("Who won the 2022 presidential race?", model, results=results)
    assert answer.status == "answered"
    assert answer.unverified_numbers == [] and answer.unknown_keys == []
    assert answer.sources[0]["key"] == "T1"
    assert answer.sources[0]["label"].startswith("contest_results(year=2022, position=PRESIDENT")
    assert answer.tool_calls[0]["key"] == "T1"


def test_invented_numbers_and_keys_are_flagged(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT"),
                   AIMessage(content="ALPHA, ANA won with 1,300 votes [T1], a record [T9]."))
    answer = ask("Who won?", model, results=results)
    assert answer.unverified_numbers == ["1300"]
    assert answer.unknown_keys == ["T9"]
    assert "appear in no tool result: 1300" in answer.render()


def test_refused_tool_call_gets_no_key_and_the_agent_can_retry(results):
    model = script(call("contest_results", year=2022, position="GOVERNOR", level="national"),
                   call("winners_by_area", year=2022, position="GOVERNOR", level="province"),
                   AIMessage(content="GOLF, GIA won Cebu with 850 votes [T1]."))
    answer = ask("Who won the governor races?", model, results=results)
    assert answer.tool_calls[0].get("refused") and "key" not in answer.tool_calls[0]
    assert answer.tool_calls[1]["key"] == "T1"
    assert answer.status == "answered" and answer.unverified_numbers == []
    assert "refused" in answer.render(verbose=True)


def test_document_answer_cites_excerpts(library):
    model = script(call("search_documents", query="how many senators can a voter pick"),
                   AIMessage(content="Each voter may vote for up to 12 senators [D1]."))
    answer = ask("How many senators can a voter pick?", model, library=library)
    assert answer.status == "answered"
    assert answer.sources[0]["kind"] == "document"
    assert "rules.md" in answer.sources[0]["label"]


def test_caveats_on_cited_results_are_shown_whatever_the_answer_says(results):
    model = script(call("contest_results", year=2019, position="SENATOR", top_n=3),
                   call("contest_results", year=2022, position="PRESIDENT", level="province",
                        province="Cebu", top_n=1),
                   AIMessage(content="DELTA, DINA topped the 2019 Senate race [T1]."))
    answer = ask("Who topped 2019?", model, results=results)
    shown = answer.render()
    assert "Notes from the data" in shown
    assert "fills several seats" in shown              # the multi-seat caveat on T1
    assert "Filtered to" not in shown                  # repeats the arguments, so left out
    assert all(n["key"] == "T1" for n in answer.data_notes)  # T2 was not cited


def test_search_call_keeps_its_query_and_uncited_passages_are_listed(library):
    model = script(call("search_documents", query="how many senators can a voter pick", k=5),
                   AIMessage(content="Each voter may vote for up to 12 senators [D1]."))
    answer = ask("How many senators can a voter pick?", model, library=library)
    assert answer.tool_calls[0]["arguments"] == {"query": "how many senators can a voter pick", "k": 5}
    returned = set(answer.tool_calls[0]["keys"])
    uncited = {e["key"] for e in answer.uncited}
    assert "D1" not in uncited and uncited == returned - {"D1"}
    assert "Returned but not cited" in answer.render(verbose=True) or not uncited


def test_the_same_passage_keeps_its_key(library):
    model = script(call("search_documents", query="senators"),
                   call("search_documents", query="senators vote"),
                   AIMessage(content="Up to 12 senators [D1]."))
    answer = ask("Senators?", model, library=library)
    first, second = answer.tool_calls[0]["keys"], answer.tool_calls[1]["keys"]
    assert set(first) & set(second)  # repeated passages reuse their D keys


def test_both_tool_sets_in_one_answer(results, library):
    model = script(call("contest_results", year=2019, position="SENATOR", top_n=3),
                   call("search_documents", query="how many senators can a voter pick"),
                   AIMessage(content="DELTA, DINA topped the 2019 race with 980 votes [T1]; "
                                     "voters can pick up to 12 senators [D1]."))
    answer = ask("Who topped 2019 and how many senators does a voter pick?", model,
                 results=results, library=library)
    assert {s["kind"] for s in answer.sources} == {"results", "document"}
    assert answer.unverified_numbers == []


def test_not_found_and_unsupported(results):
    answer = ask("Who won in 2031?", script(call("list_contests"),
                                            AIMessage(content="NOT FOUND. No 2031 data is loaded.")),
                 results=results)
    assert answer.status == "not_found"
    answer = ask("Who won?", script(AIMessage(content="ALPHA, ANA won.")), results=results)
    assert answer.status == "unsupported"
    assert answer.render().startswith("WARNING")


def test_step_limit_ends_the_run(results):
    looping = script(*[call("list_contests") for _ in range(20)])
    answer = ask("Loop?", looping, results=results, recursion_limit=5)
    assert answer.status == "gave_up"


def test_answer_is_logged(results, tmp_path):
    log = tmp_path / "copilot.jsonl"
    model = script(call("list_contests", year=2022), AIMessage(content="Two contests in 2022 [T1]."))
    ask_copilot("What ran in 2022?", model=model, results=results, model_name="scripted", log_path=log)
    record = json.loads(log.read_text().splitlines()[0])
    assert record["status"] == "answered" and record["tool_calls"][0]["tool"] == "list_contests"


def test_long_results_are_cut_with_instructions(results, monkeypatch):
    from workbench import copilot
    monkeypatch.setattr(copilot, "MAX_ROWS", 2)
    session = copilot.Session()
    tools = {t.name: t for t in copilot.build_tools(session, results, None)}
    seen = tools["contest_results"].invoke({"year": 2022, "position": "PRESIDENT", "level": "city"})
    payload = json.loads(seen.split("\n", 1)[1])
    assert payload["truncated"] and len(payload["rows"]) == 2
    assert payload["notes"][0].startswith("Only the first 2 of 15 rows are shown")
