"""Offline tests for the copilot test set: the grader, the runner and the shipped questions."""

import pytest

from workbench.copilot import CopilotAnswer
from workbench.eval_copilot import EVAL_PATH, read_questions, run_eval, score, summary

TOOLS = {"list_contests", "contest_results", "winners_by_area", "candidate_history", "find_areas", "scenario_swing",
         "candidate_swing", "list_signals", "attention", "calculate", "search_documents"}
STATUSES = {"answered", "not_found", "clarify"}


def answer(text, status="answered", tools=(), sources=(), **extra):
    return CopilotAnswer(question="q", status=status, text=text,
                         tool_calls=[{"tool": t, "arguments": {}} for t in tools],
                         sources=[{"key": "D1", "kind": "document", "label": s} for s in sources],
                         **extra)


ROW = {"id": "r_x", "question": "q", "expect_status": "answered", "expect_tools": "contest_results",
       "expect_numbers": "31528888", "expect_all": "Marcos", "expect_any": "won|led",
       "expect_source": "", "forbid": "Jesse"}


def test_a_good_answer_passes():
    result = score(ROW, answer("Bongbong Marcos won with 31,528,888 votes [T1].", tools=["contest_results"]))
    assert result.passed and result.failed == []


@pytest.mark.parametrize("text, tools, extra, reason", [
    ("Marcos won with 31,528,888 votes.", [], {}, "tools"),
    ("Marcos won with 31,000,000 votes.", ["contest_results"], {}, "numbers"),
    ("Robredo won with 31,528,888 votes.", ["contest_results"], {}, "phrases"),
    ("Marcos: 31,528,888 votes.", ["contest_results"], {}, "none"),
    ("Marcos won 31,528,888; so did Jesse.", ["contest_results"], {}, "forbidden"),
    ("Marcos won with 31,528,888 votes.", ["contest_results"], {"unverified_numbers": ["5"]}, "unverified"),
    ("Marcos won with 31,528,888 votes.", ["contest_results"], {"quote_failures": [{"keys": ["D1"], "quote": "x"}]}, "quotes"),
])
def test_each_expectation_can_fail(text, tools, extra, reason):
    result = score(ROW, answer(text, tools=tools, **extra))
    assert not result.passed and any(f.startswith(reason) for f in result.failed)


def test_status_and_source_checks():
    row = {"id": "d_x", "question": "q", "expect_status": "not_found|clarify", "expect_source": "Step 1"}
    assert not score(row, answer("x", status="answered")).passed
    assert score(row, answer("NOT FOUND", status="not_found", sources=["guide, section \"Step 1: Decide\""])).passed
    assert "source 'Step 1' not cited" in score(row, answer("NOT FOUND", status="not_found")).failed


def test_runner_counts_errors_and_stops_when_out_of_quota():
    rows = [dict(ROW, id="r_a"), dict(ROW, id="r_b"), dict(ROW, id="r_c")]
    replies = iter([answer("Marcos won with 31,528,888 votes.", tools=["contest_results"]),
                    ValueError("boom"), RuntimeError("429 RESOURCE_EXHAUSTED")])

    def ask(question):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    scores = run_eval(rows, ask, echo=lambda line: None)
    assert [s.passed for s in scores] == [True, False, False]
    assert scores[1].failed[0].startswith("error ValueError")
    text = summary(scores)
    assert "Passed 1/3" in text and "results" in text


def test_shipped_questions_are_well_formed():
    rows = read_questions(EVAL_PATH)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) >= 20
    for row in rows:
        assert set(row["expect_status"].split("|")) <= STATUSES, row["id"]
        tools = {t for group in row["expect_tools"].split(";") for t in group.split("|") if t}
        assert tools <= TOOLS, row["id"]
        assert row["id"].split("_")[0] in {"r", "s", "d", "n", "m"}


def test_either_of_two_tools_will_do():
    row = {"id": "m_x", "question": "q", "expect_tools": "contest_results|winners_by_area;search_documents"}
    assert score(row, answer("x", tools=["winners_by_area", "search_documents"])).passed
    assert not score(row, answer("x", tools=["winners_by_area"])).passed


def test_misattributed_numbers_fail_the_answer():
    row = {"id": "r_x", "question": "q"}
    wrong = answer("x", misattributed=[{"number": "1,240", "said_of": "BRAVO", "belongs_to": ["ALPHA"]}])
    result = score(row, wrong)
    assert not result.passed and result.failed[0].startswith("misattributed 1,240 to BRAVO")


def test_numbers_can_have_alternatives_and_calls_are_kept_for_the_log():
    row = {**ROW, "expect_numbers": "31528888|58.77"}
    assert score(row, answer("Marcos won with 58.77% [T1].", tools=["contest_results"])).passed
    assert not score(row, answer("Marcos won easily [T1].", tools=["contest_results"])).passed
    leaked = score(ROW, answer("Marcos won with 31,528,888 votes [T1].", tools=["contest_results"],
                               leaked=["[calculate with values"]))
    assert leaked.failed == ["tool command in answer (1)"]
    refused = CopilotAnswer(question="q", status="clarify", text="Which one?", tool_calls=[
        {"tool": "contest_results", "arguments": {"city": "San Jose"}, "refused": "AMBIGUOUS: SAN JOSE ..."}])
    assert 'contest_results({"city": "San Jose"}) REFUSED: AMBIGUOUS' in score(ROW, refused).calls
