"""Offline tests for the results database, the checks and the query tools."""

import json

import pandas as pd
import pytest

from workbench import db, validate
from workbench.sources import STANDARD_COLUMNS, openhalalan
from workbench.text import clean_text, name_key
from workbench.tools import ResultsTools, ToolError

# ---------------------------------------------------------------- text cleaning


def test_clean_text_undoes_double_escaping_and_uppercase_entities():
    assert clean_text("PEOPLE&AMP;APOS;S PARTY") == "PEOPLE'S PARTY"
    assert clean_text("BA&AMP;NTILDE;ARES") == "BAÑARES"
    assert clean_text("  dela   rosa ") == "DELA ROSA"
    assert clean_text("") is None and clean_text(None) is None


def test_name_key_ignores_accents_punctuation_and_suffixes():
    assert name_key("BAÑARES") == name_key("BANARES") == "BANARES"
    assert name_key("MARCOS JR.") == "MARCOS"
    assert name_key("DE GUZMAN") == "DE GUZMAN"


# --------------------------------------------------------------------- adapter


def test_adapter_returns_standard_table(openhalalan_file):
    table = openhalalan.read(openhalalan_file)
    assert list(table.columns) == STANDARD_COLUMNS
    assert table.loc[table["province"] == "AMERICAS", "is_geographic"].eq(False).all()
    assert "PEOPLE'S PARTY" in set(table["party"])
    assert table["votes"].notna().all()


def test_adapter_fills_blank_last_names_from_the_candidate(tmp_path):
    path = tmp_path / "blank.csv"
    pd.DataFrame({"year": [2022], "position": ["MAYOR"], "province": ["CEBU"],
                  "city": ["CARCAR"], "candidate_name": ["ROMEO, RIA"], "last_name": [None],
                  "votes": [10]}).to_csv(path, index=False)
    assert openhalalan.read(path)["last_name"].item() == "ROMEO"


def test_adapter_names_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"year": [2022], "votes": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        openhalalan.read(path)


def test_reload_replaces_rows_instead_of_adding(loaded, openhalalan_file):
    before = loaded.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    table = openhalalan.read(openhalalan_file)
    db.load_results(loaded, table, source_id="openhalalan:test", adapter="openhalalan",
                    file_path=openhalalan_file)
    assert loaded.execute("SELECT COUNT(*) FROM results").fetchone()[0] == before
    assert loaded.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1


# ---------------------------------------------------------------------- checks


def test_structural_checks_pass_but_flag_the_zero_vote_race(loaded):
    checks = validate.structural_checks(loaded, "openhalalan:test").set_index("check")
    errors = checks[checks["severity"] == "error"]
    assert errors["passed"].all()
    assert checks.loc["locality races with zero total votes", "count"] == 1


def test_duplicate_rows_are_an_error(loaded):
    loaded.execute("""INSERT INTO results SELECT * FROM results
                      WHERE position = 'PRESIDENT' AND city = 'CARCAR' LIMIT 1""")
    checks = validate.structural_checks(loaded, "openhalalan:test").set_index("check")
    assert not checks.loc["duplicate candidate rows in one locality", "passed"]


def _reference(bravo_votes):
    return pd.DataFrame([
        (2022, "PRESIDENT", "ALPHA", "ANA", 1240),
        (2022, "PRESIDENT", "BRAVO", "BEN", bravo_votes),
        (2022, "PRESIDENT", "CHARLIE", "CARL", 130),
        (2019, "SENATOR", "DELTA", "DINA", 980),
        (2019, "SENATOR", "ECHO", "ED", 910),
        (2019, "SENATOR", "FOX", "FAY", 800),
    ], columns=["year", "position", "last_name", "first_name_hint", "official_votes"]).assign(
        source_name="test", source_url="", note="")


def test_official_totals_and_gate1(loaded):
    checks = validate.structural_checks(loaded, "openhalalan:test")

    totals = validate.official_totals_check(loaded, "openhalalan:test", _reference(980))
    assert (totals["status"] == "match").all()
    assert totals.loc[totals["last_name"] == "ALPHA", "data_votes"].item() == 1240  # overseas in
    gate = validate.gate1(checks, totals)
    assert gate.passed and gate.years_matched == [2019, 2022]

    totals = validate.official_totals_check(loaded, "openhalalan:test", _reference(990))
    assert totals.loc[totals["last_name"] == "BRAVO", "status"].item() == "mismatch"
    assert not validate.gate1(checks, totals).passed


def test_unmatched_reference_names_get_suggestions(loaded):
    ref = _reference(980).iloc[:1].assign(last_name="ALFA")
    totals = validate.official_totals_check(loaded, "openhalalan:test", ref)
    assert totals["status"].item() == "unmatched"
    assert "ALPHA, ANA" in totals["suggestions"].item()


def test_shipped_reference_and_scope_files_load():
    ref = pd.read_csv("config/official_totals.csv")
    assert {"year", "position", "last_name", "official_votes", "source_url"} <= set(ref.columns)
    assert sorted(ref["year"].unique()) == [2019, 2022]
    scope = pd.read_csv("config/position_scope.csv", dtype=str, keep_default_na=False)
    assert set(scope["scope"]) <= set(db.SCOPES)


# ----------------------------------------------------------------------- tools


@pytest.fixture
def tools(loaded):
    return ResultsTools(loaded)


def test_national_results_include_overseas_posts(tools):
    result = tools.contest_results(2022, "president")
    votes = dict(zip(result.data["candidate"], result.data["votes"]))
    assert votes == {"ALPHA, ANA": 1240, "BRAVO, BEN": 980, "CHARLIE, CARL": 130}
    assert result.data["share_pct"].sum() == pytest.approx(100, abs=0.05)
    assert result.provenance[0]["source_id"] == "openhalalan:test"


def test_province_breakdown_leaves_out_overseas_posts(tools):
    data = tools.contest_results(2022, "PRESIDENT", level="province").data
    assert "AMERICAS" not in set(data["province"])
    cebu = data[data["province"] == "CEBU"].set_index("candidate")
    assert cebu.loc["ALPHA, ANA", "votes"] == 700
    assert cebu.loc["ALPHA, ANA", "race_total_votes"] == 1170


def test_city_level_keeps_same_named_cities_apart(tools):
    data = tools.contest_results(2022, "PRESIDENT", level="city", top_n=1).data
    san_jose = data[data["city"] == "SAN JOSE"].set_index("province")
    assert san_jose.loc["ANTIQUE", "candidate"] == "BRAVO, BEN"
    assert san_jose.loc["BATANGAS", "candidate"] == "ALPHA, ANA"


def test_place_names_that_could_mean_several_places_are_sent_back_as_a_question(loaded):
    # The real source names Cebu City just "CEBU", inside province CEBU. Make the same case here.
    loaded.execute("""INSERT INTO results SELECT * REPLACE ('ANTIQUE' AS city) FROM results
                      WHERE province = 'ANTIQUE' AND city = 'SIBALOM'""")
    tools = ResultsTools(loaded)
    with pytest.raises(ToolError, match="AMBIGUOUS: ANTIQUE could mean the province ANTIQUE"):
        tools.contest_results(2022, "PRESIDENT", level="city", city="Antique")
    with pytest.raises(ToolError, match="SAN JOSE in ANTIQUE .* SAN JOSE in BATANGAS"):
        tools.contest_results(2022, "PRESIDENT", level="city", city="San Jose")
    named = tools.contest_results(2022, "PRESIDENT", level="city", province="Antique", city="Antique")
    assert set(named.data["city"]) == {"ANTIQUE"}  # both given: the choice was explicit
    assert len(tools.contest_results(2022, "PRESIDENT", level="city", city="Carcar").data) == 3


def test_candidate_swing_compares_shares_by_area(loaded):
    # Make ALPHA, ANA also the 2019 senate candidate (in DELTA's place), then compare.
    loaded.execute("UPDATE results SET candidate = 'ALPHA, ANA', last_name = 'ALPHA' "
                   "WHERE year = 2019 AND candidate = 'DELTA, DINA'")
    swing = ResultsTools(loaded).candidate_swing("Alpha", 2019, "SENATOR", 2022, "PRESIDENT")
    cebu = swing.data.set_index("province").loc["CEBU"]
    assert (cebu["votes_a"], cebu["votes_b"]) == (550, 700)           # 400+150 and 500+200
    assert cebu["share_a"] == pytest.approx(36.67) and cebu["share_b"] == pytest.approx(59.83)
    assert cebu["change_pts"] == pytest.approx(23.16)
    assert list(swing.data["change_pts"].abs()) == sorted(swing.data["change_pts"].abs(), reverse=True)
    assert any("different races" in n for n in swing.notes)
    assert any(n.startswith("Largest rise:") for n in swing.notes)


def test_candidate_swing_refuses_unknown_and_unclear_names(tools):
    with pytest.raises(ToolError, match="No candidate 'NOBODY'"):
        tools.candidate_swing("Nobody", 2022, "PRESIDENT", 2019, "SENATOR")
    with pytest.raises(ToolError, match="decided at province level"):
        tools.candidate_swing("Golf", 2022, "GOVERNOR", 2022, "GOVERNOR", level="national")


def test_local_races_cannot_be_added_up_nationally(tools):
    with pytest.raises(ToolError, match="decided at province level"):
        tools.contest_results(2022, "GOVERNOR", level="national")


def test_multi_seat_race_gets_a_note_and_no_winner_table(tools):
    result = tools.contest_results(2019, "SENATOR")
    assert any("share of all votes cast" in note for note in result.notes)
    with pytest.raises(ToolError, match="elects several people"):
        tools.winners_by_area(2019, "SENATOR")


def test_winners_by_area_margins_and_ties(tools):
    data = tools.winners_by_area(2022, "GOVERNOR", level="province").data.set_index("province")
    assert data.loc["CEBU", "leader"] == "GOLF, GIA"
    assert data.loc["CEBU", "margin_pct"] == pytest.approx(100 * 600 / 1100, abs=0.01)
    assert data.loc["BATANGAS", "tie"]


def test_candidate_history_ranks_within_the_right_race(tools):
    national = tools.candidate_history("bravo").data.iloc[0]
    assert (national["area"], national["rank"], national["votes"]) == ("NATIONAL", 2, 980)
    governor = tools.candidate_history("JULIET").data.iloc[0]
    assert governor["area"] == "ANTIQUE" and governor["rank"] == 2
    assert governor["share_pct"] == pytest.approx(100 * 225 / 525, abs=0.01)


def test_find_areas_returns_both_san_joses(tools):
    data = tools.find_areas("san jose").data
    assert sorted(data["province"]) == ["ANTIQUE", "BATANGAS"]
    assert tools.find_areas("CEBOO").notes  # no hit, suggestions in the note


def test_bad_arguments_are_refused_with_help(tools):
    with pytest.raises(ToolError, match="Positions in 2022"):
        tools.contest_results(2022, "MAYOR")
    with pytest.raises(ToolError, match="Years loaded"):
        tools.contest_results(1998, "PRESIDENT")
    with pytest.raises(ToolError, match="level must be"):
        tools.contest_results(2022, "PRESIDENT", level="barangay")


def test_injection_text_is_treated_as_data(tools, loaded):
    with pytest.raises(ToolError):
        tools.contest_results(2022, "PRESIDENT'; DROP TABLE results; --")
    assert loaded.execute("SELECT COUNT(*) FROM results").fetchone()[0] > 0
    assert tools.find_areas("%").data.empty


def test_two_sources_require_a_choice(loaded, openhalalan_file):
    table = openhalalan.read(openhalalan_file)
    db.load_results(loaded, table, source_id="other", adapter="openhalalan",
                    file_path=openhalalan_file)
    with pytest.raises(ToolError, match="Several sources"):
        ResultsTools(loaded)
    assert ResultsTools(loaded, "other").contest_results(2022, "PRESIDENT").data["votes"].sum() == 2350


def test_tool_output_is_json_ready(tools):
    for result in [tools.list_contests(), tools.contest_results(2022, "PRESIDENT"),
                   tools.winners_by_area(2022, "GOVERNOR"), tools.candidate_history("ALPHA")]:
        json.dumps(result.to_dict())


def test_scenario_swing_flips_areas_and_says_what_each_would_need(tools):
    # Fixture, 2022 president: CEBU Alpha 700 / Bravo 400 / Charlie 70 (1170);
    # ANTIQUE 180 / 340 / 15 (535); BATANGAS 300 / 200 / 40 (540).
    result = tools.scenario_swing(2022, "PRESIDENT", gainer="Bravo", loser="Alpha", points=10)
    rows = result.data.set_index("province")
    assert list(rows.index[rows["flipped"]]) == ["BATANGAS"]                 # 254 v 246
    assert rows.loc["BATANGAS", "gainer_share_after"] == pytest.approx(47.04)
    assert rows.loc["CEBU", "swing_to_flip_pts"] == pytest.approx(12.83)     # 150 of 1170 votes
    assert rows.loc["BATANGAS", "swing_to_flip_pts"] == pytest.approx(9.26)  # 50 of 540
    assert pd.isna(rows.loc["ANTIQUE", "swing_to_flip_pts"])                 # Bravo already leads
    assert result.notes[0].startswith("Uniform swing of 10 points from ALPHA, ANA to BRAVO, BEN: "
                                      "1 area changes (BATANGAS)")


def test_scenario_swing_refuses_what_it_cannot_model(tools):
    with pytest.raises(ToolError, match="elects several people"):
        tools.scenario_swing(2019, "SENATOR", gainer="Echo", loser="Delta", points=5)
    with pytest.raises(ToolError, match="between -50 and 50"):
        tools.scenario_swing(2022, "PRESIDENT", gainer="Bravo", loser="Alpha", points=80)
    with pytest.raises(ToolError, match="No candidate 'ZULU'"):
        tools.scenario_swing(2022, "PRESIDENT", gainer="Zulu", loser="Alpha", points=5)


TOWN_CALLED_CEBU = """INSERT INTO results SELECT * REPLACE ('CEBU' AS city) FROM results
                      WHERE province = 'ANTIQUE' AND city = 'SIBALOM'"""  # Bravo led Sibalom


def test_a_province_named_like_a_town_is_questioned_only_when_the_leaders_differ(loaded):
    loaded.execute(TOWN_CALLED_CEBU)
    loaded.execute("""INSERT INTO results SELECT * REPLACE ('ANTIQUE' AS city) FROM results
                      WHERE province = 'ANTIQUE' AND city = 'SIBALOM'""")
    tools = ResultsTools(loaded)
    message = tools.province_reading_conflict(2022, "president", "Cebu")
    assert message.startswith("AMBIGUOUS: CEBU could mean the province CEBU")
    assert "province of Cebu (Ana Alpha led)" in message and "in Antique (Ben Bravo led)" in message
    assert tools.province_reading_conflict(2022, "PRESIDENT", "Antique") is None  # Bravo led both
    assert tools.province_reading_conflict(2022, "GOVERNOR", "Cebu") is None  # a provincial race
    assert tools.province_reading_conflict(2022, "PRESIDENT", "Carcar") is None  # not a province


def test_places_are_read_the_way_people_write_them(tools):
    assert tools.resolve_area("province", "Cebu Province") == ("CEBU", "Read 'Cebu Province' as province CEBU.")
    assert tools.resolve_area("province", "Province of Antique")[0] == "ANTIQUE"
    assert tools.resolve_area("region", "Central Visayas")[0] == "REGION VII"
    assert tools.resolve_area("city", "Cebu City") == ("CEBU CITY", None)  # stored with the word: kept
    assert tools.resolve_area("province", "Atlantis") == ("ATLANTIS", None)
    result = tools.contest_results(2022, "PRESIDENT", level="province", province="Antique Province", top_n=1)
    assert list(result.data["province"]) == ["ANTIQUE"] and "Read 'Antique Province'" in result.notes[0]
    found = tools.find_areas("Antique Province")
    assert set(found.data["province"]) == {"ANTIQUE"} and "matching 'ANTIQUE'" in found.notes[0]


def test_saying_city_rules_out_the_province_and_picks_a_clearly_largest_place(loaded):
    loaded.execute("UPDATE results SET votes = votes * 10 WHERE province = 'BATANGAS' AND city = 'SAN JOSE'")
    tools = ResultsTools(loaded)
    with pytest.raises(ToolError, match="AMBIGUOUS: SAN JOSE"):
        tools.contest_results(2022, "PRESIDENT", level="city", city="San Jose")  # no "city": still asks
    result = tools.contest_results(2022, "PRESIDENT", level="city", city="San Jose City", top_n=1)
    assert list(result.data["province"]) == ["BATANGAS"]
    assert any("by far the largest" in note for note in result.notes)
