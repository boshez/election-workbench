"""Offline tests for the copilot agent: a scripted model plays the AI, the tools are real.

The results database is the synthetic one from conftest.py (made-up names), and the
library holds one invented document.
"""

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from workbench.copilot import (Conversation, Session, ask_copilot, build_tools, cited_keys,
                               says_not_found, unverified_numbers)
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
    kwargs.setdefault("repair", False)  # these tests look at the checks; repair has its own tests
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


# ------------------------------------------------------------- new behaviour

def test_calculate_works_on_tool_numbers_and_its_result_is_checkable(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   call("calculate", operation="difference", values=[1240, 980],
                        labels=["ALPHA", "BRAVO"]),
                   AIMessage(content="Ana Alpha led Ben Bravo by 260 votes [T2], 1240 to 980 [T1]."))
    answer = ask("By how much did Alpha lead?", model, results=results)
    assert answer.status == "answered" and answer.unverified_numbers == []
    assert {s["kind"] for s in answer.sources} == {"results", "calculation"}
    assert any("ALPHA = 1,240" in s["label"] for s in answer.sources)


def test_calculate_refuses_numbers_no_tool_returned(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   call("calculate", operation="difference", values=[1240, 999]),
                   AIMessage(content="Alpha had 1240 votes [T1]."))
    answer = ask("By how much did Alpha lead?", model, results=results)
    refused = [c for c in answer.tool_calls if c["tool"] == "calculate"][0]
    assert "999" in refused["refused"] and "no tool result" in refused["refused"]


def test_follow_up_questions_reuse_earlier_results(results):
    conversation = Conversation()
    first = ask("Who led in 2022?", script(call("contest_results", year=2022, position="PRESIDENT"),
                                           AIMessage(content="ALPHA, ANA led with 1240 votes [T1].")),
                results=results, conversation=conversation)
    second = ask("And how many did Bravo get?",
                 script(AIMessage(content="Ben Bravo got 980 votes [T1].")),
                 results=results, conversation=conversation)
    assert first.turn == 1 and second.turn == 2
    assert second.status == "answered" and second.sources[0]["key"] == "T1"
    assert second.unverified_numbers == [] and second.tool_calls == [] and second.uncited == []
    assert len(conversation.recent()) == len(conversation.messages)


def test_memory_keeps_only_the_last_turns():
    from langchain_core.messages import HumanMessage
    conversation = Conversation()
    conversation.messages = [HumanMessage(f"q{i}") if i % 2 == 0 else AIMessage(f"a{i}")
                             for i in range(10)]  # five turns
    kept = conversation.recent(keep_turns=2)
    assert [m.content for m in kept] == ["q6", "a7", "q8", "a9"]


def test_quotes_before_document_keys_are_checked(library):
    def run(text):
        return ask("Senators?", script(call("search_documents", query="how many senators"),
                                       AIMessage(content=text)), library=library)
    good = run('Voters "may vote for up to 12 senators" [D1].')
    assert good.quote_failures == [] and good.unquoted_citations == []
    bad = run('Voters "may vote for up to 15 senators" [D1].')
    assert bad.quote_failures == [{"keys": ["D1"], "quote": "may vote for up to 15 senators"}]
    bare = run("Voters may pick up to 12 senators [D1].")
    assert bare.unquoted_citations == ["D1"]


def test_an_ambiguous_place_turns_into_a_question(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", level="city", city="San Jose"),
                   AIMessage(content="Which San Jose do you mean: the one in Antique or in Batangas?"))
    answer = ask("Who won San Jose in 2022?", model, results=results)
    assert answer.status == "clarify"
    assert answer.tool_calls[0]["refused"].startswith("AMBIGUOUS")
    assert "WARNING" not in answer.render()


def test_router_answers_out_of_scope_questions_without_tools(results):
    answer = ask("What's the weather in Manila?", script(AIMessage(content="out_of_scope")),
                 results=results, use_router=True)
    assert answer.status == "not_found" and answer.route == "out_of_scope"
    assert answer.tool_calls == []


def test_router_narrows_the_tools(results, library):
    model = script(AIMessage(content="documents"),
                   call("search_documents", query="senators"),
                   AIMessage(content='Up to "12 senators" [D1].'))
    answer = ask("How many senators can a voter pick?", model, results=results, library=library,
                 use_router=True)
    assert answer.route == "documents" and answer.status == "answered"


class QuotaModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")


def test_a_model_out_of_quota_hands_over_to_the_fallback(results):
    from workbench.copilot import ask_with_fallback
    models = {"first": QuotaModel(messages=iter([])),
              "second": script(call("list_contests"), AIMessage(content="Data from 2019 to 2025 [T1]."))}
    answer = ask_with_fallback("What is loaded?", ["first", "second"], models.get,
                               results=results, log_path=None)
    assert answer.model == "second" and answer.status == "answered"


def test_tool_rows_carry_readable_names_and_progress_is_reported(results):
    seen = []
    conversation = Conversation(session=Session(on_call=lambda tool, args: seen.append(tool)))
    ask("Who led?", script(call("contest_results", year=2022, position="PRESIDENT", top_n=1),
                          AIMessage(content="Ana Alpha led [T1].")),
        results=results, conversation=conversation)
    assert seen == ["contest_results"]
    assert '"candidate_name": "Ana Alpha"' in conversation.session.evidence["T1"].text


# ------------------------------------------------------------------- repair

def test_problems_go_back_to_the_model_once_and_the_revision_is_kept(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   AIMessage(content="Alpha won with 1240 votes, 55.55% of the total [T1]."),
                   AIMessage(content="Alpha won with 1240 votes [T1]."))
    answer = ask("Who won?", model, results=results, repair=True)
    assert answer.text == "Alpha won with 1240 votes [T1]."
    assert answer.unverified_numbers == []
    assert answer.repaired and "55.55" in answer.repaired[0]


def test_not_found_without_searching_is_sent_back_to_search(results, library):
    model = script(AIMessage(content="NOT FOUND. Nothing about senators."),
                   call("search_documents", query="senators per voter"),
                   AIMessage(content='Voters "may vote for up to 12 senators" [D1].'))
    answer = ask("How many senators can a voter pick?", model, results=results, library=library,
                 repair=True)
    assert answer.status == "answered" and "search_documents" in [c["tool"] for c in answer.tool_calls]
    assert "without searching" in answer.repaired[0]


def test_a_polite_refusal_is_asked_to_say_not_found(results):
    model = script(AIMessage(content="I cannot predict future elections."),
                   AIMessage(content="NOT FOUND. There are no forecasts, only results up to 2025."))
    answer = ask("Who will win in 2028?", model, results=results, repair=True)
    assert answer.status == "not_found" and answer.repaired


def test_a_failed_repair_keeps_the_first_answer(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   AIMessage(content="Alpha won with 99,999 votes [T1]."))  # nothing left for the repair
    answer = ask("Who won?", model, results=results, repair=True)
    assert answer.text == "Alpha won with 99,999 votes [T1]." and answer.unverified_numbers == ["99999"]
    assert answer.repaired == []


def test_good_answers_are_not_sent_back(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   AIMessage(content="Alpha won with 1240 votes in the 2022 race [T1]."))
    answer = ask("Who won?", model, results=results, repair=True)
    assert answer.repaired == [] and answer.unverified_numbers == []  # 2022 is a year, not a figure


def test_elided_quotes_are_accepted(library):
    answer = ask("Senators?", script(call("search_documents", query="senators"),
                                     AIMessage(content='The rules: "Each voter may vote ... 12 senators" [D1].')),
                 library=library)
    assert answer.quote_failures == []


def test_winners_tally_and_leader_filter(results):
    from workbench.tools import ResultsTools
    tools = results
    out = tools.winners_by_area(2022, "PRESIDENT", leader="Bravo")
    assert set(out.data["province"]) == {"ANTIQUE"}
    assert out.notes[0].startswith("Areas led, out of 3:")
    assert "BRAVO led 1 areas: ANTIQUE." in out.notes[1]


# ------------------------------------------------------ second round of fixes

def test_a_province_that_shares_its_name_with_a_town_gets_a_note(loaded):
    from workbench.tools import ResultsTools
    loaded.execute("""INSERT INTO results SELECT * REPLACE ('ANTIQUE' AS city) FROM results
                      WHERE province = 'ANTIQUE' AND city = 'SIBALOM'""")
    notes = ResultsTools(loaded).contest_results(2022, "PRESIDENT", level="province", province="Antique").notes
    assert any(n.startswith("ANTIQUE is also the name of a city or town (in ANTIQUE)") for n in notes)


def test_merge_hits_alternates_and_drops_repeats():
    from types import SimpleNamespace as Hit
    from workbench.copilot import merge_hits
    a = [Hit(chunk_id=c) for c in ("x", "y", "z")]
    b = [Hit(chunk_id=c) for c in ("y", "w")]
    assert [h.chunk_id for h in merge_hits(a, b, limit=4)] == ["x", "y", "w", "z"]  # x, y | (y), w | z
    assert [h.chunk_id for h in merge_hits(a, b, limit=2)] == ["x", "y"]


def test_document_search_also_uses_the_users_own_words():
    from types import SimpleNamespace
    seen = []
    library = SimpleNamespace(search=lambda query, k=5, **kw: seen.append(query) or [])
    ask("What should the index be tested against first?",
        script(call("search_documents", query="index validation"), AIMessage(content="NOT FOUND.")),
        library=library)
    assert seen == ["index validation", "What should the index be tested against first?"]


def test_not_found_counts_at_the_start_of_any_line_and_numbers_are_still_checked(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=1),
                   AIMessage(content="Alpha had 1240 votes [T1].\n\n**NOT FOUND** - no total of 99,999 exists."))
    answer = ask("What is the grand total?", model, results=results)
    assert answer.status == "not_found"
    assert answer.unverified_numbers == ["99999"]



# ------------------------------------------------- numbers paired with names

def test_numbers_pinned_on_the_wrong_person_or_place_are_caught(results):
    from workbench.copilot import misattributed_numbers
    session = Session()
    session.questions.append("q")
    tools = {t.name: t for t in build_tools(session, results, None)}
    tools["contest_results"].func(year=2022, position="PRESIDENT", top_n=3)             # T1 national
    tools["winners_by_area"].func(year=2022, position="PRESIDENT", level="province")    # T2 by province
    right = "Ana Alpha won with 1,240 votes, ahead of Ben Bravo with 980 [T1]."
    swapped = "Ben Bravo won with 1,240 votes, ahead of Ana Alpha with 980 [T1]."
    assert misattributed_numbers(right, session.evidence) == []
    assert [w["said_of"] for w in misattributed_numbers(swapped, session.evidence)] == ["BRAVO", "ALPHA"]
    # Alpha led Cebu with 700 votes; Bravo led Antique with 340.
    assert misattributed_numbers("In Cebu, Alpha led with 700 votes [T2].", session.evidence) == []
    wrong_place = misattributed_numbers("In Antique, Alpha led with 700 votes [T2].", session.evidence)
    assert wrong_place == [{"number": "700", "said_of": "ANTIQUE", "belongs_to": ["CEBU"]}]
    runner_up = misattributed_numbers("In Cebu, Bravo got 700 votes [T2].", session.evidence)
    assert runner_up and runner_up[0]["belongs_to"] == ["ALPHA"]  # 700 is the leader's column


def test_a_misattributed_number_goes_to_the_repair_round(results):
    model = script(call("contest_results", year=2022, position="PRESIDENT", top_n=2),
                   AIMessage(content="Ben Bravo won with 1,240 votes [T1]."),
                   AIMessage(content="Ana Alpha won with 1,240 votes [T1]."))
    answer = ask("Who won?", model, results=results, repair=True)
    assert answer.text.startswith("Ana Alpha") and answer.misattributed == []
    assert "not Bravo's figure" in answer.repaired[0]


def test_build_tools_is_importable_for_the_checks():
    assert callable(build_tools)


# ------------------------------------------------- province or town of the same name

def test_a_province_that_shares_a_town_name_is_asked_about_when_the_leaders_differ(loaded):
    from tests.test_results_db import TOWN_CALLED_CEBU
    loaded.execute(TOWN_CALLED_CEBU)
    results = ResultsTools(loaded)
    model = script(call("contest_results", year=2022, position="PRESIDENT", level="province", province="Cebu"),
                   AIMessage(content="Do you mean the province of Cebu or the town of Cebu in Antique?"))
    answer = ask("Who led Cebu in 2022?", model, results=results)
    assert answer.status == "clarify"
    assert answer.tool_calls[0]["refused"].startswith("AMBIGUOUS: CEBU could mean")

    # Towns inside the province: the province is clearly meant, no question.
    model = script(call("winners_by_area", year=2022, position="PRESIDENT", level="city", province="Cebu"),
                   AIMessage(content="Ana Alpha led both towns [T1]."))
    assert ask("Who led each town in Cebu?", model, results=results).status == "answered"


def test_saying_province_settles_it_for_follow_ups_too(loaded):
    from tests.test_results_db import TOWN_CALLED_CEBU
    loaded.execute(TOWN_CALLED_CEBU)
    results, conversation = ResultsTools(loaded), Conversation()
    first = ask("Who led Cebu province in 2022?", script(
        call("contest_results", year=2022, position="PRESIDENT", province="Cebu", top_n=1),
        AIMessage(content="Ana Alpha led [T1].")), results=results, conversation=conversation)
    assert first.status == "answered"
    follow_up = ask("And who came second there?", script(
        call("contest_results", year=2022, position="PRESIDENT", province="Cebu", top_n=2),
        AIMessage(content="Ben Bravo came second [T2].")), results=results, conversation=conversation)
    assert follow_up.status == "answered" and "refused" not in follow_up.tool_calls[0]


def test_not_found_in_words_counts_unless_data_is_cited():
    for text in ["The documents do not contain the sample size. Polls are compiled by hand [D1].",
                 "I couldn't find a sample size in the documents.",
                 "None of the documents give a sample size [D1].",
                 "There is no information about the sample size."]:
        assert says_not_found(text, ["D1"]), text
    assert not says_not_found("The documents do not mention turnout, but Ana Alpha led [T1].", ["T1"])
    assert not says_not_found("Ana Alpha led. The documents do not say why [D1].", ["D1"])


def test_tool_commands_written_into_the_answer_are_caught():
    from workbench.copilot import leaked_tool_calls
    text = ("Marcos received [calculate with values: [442393, 1181533] and operation: share_pct] [T1]. "
            "Then contest_results(year=2022, position='PRESIDENT') shows more.")
    assert [c.split()[0] for c in leaked_tool_calls(text)] == ["[calculate", "contest_results(year=2022,"]
    assert leaked_tool_calls("I cannot calculate a national sum; attention (pageviews) rose [T1].") == []


def test_a_question_back_after_an_ambiguous_place_is_a_question_even_with_a_citation(loaded):
    results = ResultsTools(loaded)
    model = script(call("contest_results", year=2022, position="PRESIDENT", level="city", city="San Jose"),
                   call("contest_results", year=2022, position="PRESIDENT", level="province", top_n=1),
                   AIMessage(content="Do you mean San Jose in Antique or in Batangas? Ana Alpha led overall [T2]?"))
    assert ask("Who led San Jose?", model, results=results).status == "clarify"


def test_a_quote_need_not_copy_a_link_address():
    from workbench.copilot import Evidence, check_quotes
    passage = ("Mother tongue appears only as a [freedom-of-information request](https://foi.gov.ph/x), "
               "so confirm it is a ready download.")
    evidence = {"D1": Evidence("D1", "document", "search_documents", {}, "guide", passage)}
    good = 'It says "appears only as a freedom-of-information request, so confirm it is a ready download" [D1].'
    assert check_quotes(good, evidence)[0] == []
    assert check_quotes('It says "appears only as a census table" [D1].', evidence)[0] != []
