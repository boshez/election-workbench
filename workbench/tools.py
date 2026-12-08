"""Query tools: the only way the Phase 2 copilot will get numbers.

Every tool
- takes plain, typed arguments and checks them against what is in the database,
- runs fixed SQL with bound parameters (no SQL text ever comes from a user or a model),
- returns a ToolResult: the table, notes on how to read it, and where the data came from.

The docstrings are written for the agent as much as for people: in Phase 2 they
become the tool descriptions the model reads.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from workbench.text import clean_text, display_name

LEVEL_COLUMNS = {
    "national": [],
    "region": ["region"],
    "province": ["province"],
    "district": ["province", "district"],
    "city": ["province", "city"],  # city names repeat across provinces
}
# How people write places that the source stores plainly: "Quezon Province" is QUEZON,
# "Cebu City" is CEBU (the source has no "CITY" suffixes), "Region IV-A" is REGION IV A.
AREA_AFFIXES = {"province": (r"^PROVINCE OF\s+", r"\s+PROVINCE$"),
                "city": (r"^CITY OF\s+", r"\s+CITY$")}
REGION_NAMES = {
    "NCR": "NATIONAL CAPITAL REGION", "METRO MANILA": "NATIONAL CAPITAL REGION",
    "CAR": "CORDILLERA ADMINISTRATIVE REGION", "CORDILLERA": "CORDILLERA ADMINISTRATIVE REGION",
    "ILOCOS": "REGION I", "ILOCOS REGION": "REGION I", "CAGAYAN VALLEY": "REGION II",
    "CENTRAL LUZON": "REGION III", "CALABARZON": "REGION IV A", "MIMAROPA": "REGION IV B",
    "BICOL": "REGION V", "BICOL REGION": "REGION V", "WESTERN VISAYAS": "REGION VI",
    "CENTRAL VISAYAS": "REGION VII", "EASTERN VISAYAS": "REGION VIII",
    "ZAMBOANGA PENINSULA": "REGION IX", "NORTHERN MINDANAO": "REGION X",
    "DAVAO REGION": "REGION XI", "SOCCSKSARGEN": "REGION XII", "CARAGA": "REGION XIII",
}

SCOPE_RANK = {"national": 0, "region": 1, "province": 2, "district": 3, "city": 4}
MAX_HISTORY_CONTESTS = 40
MAX_HISTORY_ROWS = 200


class ToolError(ValueError):
    """Bad arguments. The message says what is available or how to fix the call."""


@dataclass
class ToolResult:
    tool: str
    arguments: dict
    data: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)

    def to_dict(self, max_rows: int = 200) -> dict:
        rows = self.data.head(max_rows).astype(object).where(self.data.head(max_rows).notna(), None)
        return {
            "tool": self.tool,
            "arguments": self.arguments,
            "row_count": len(self.data),
            "truncated": len(self.data) > max_rows,
            "rows": rows.to_dict("records"),
            "notes": self.notes,
            "provenance": self.provenance,
        }


class ResultsTools:
    def __init__(self, con: duckdb.DuckDBPyConnection, source_id: str | None = None):
        self.con = con
        loaded = [row[0] for row in con.execute(
            "SELECT source_id FROM sources ORDER BY source_id").fetchall()]
        if source_id:
            if source_id not in loaded:
                raise ToolError(f"source_id {source_id!r} is not loaded. Loaded: {loaded}")
            self.source_id = source_id
        elif len(loaded) == 1:
            self.source_id = loaded[0]
        elif not loaded:
            raise ToolError("No results are loaded yet. Run: python -m workbench.build_db --file ...")
        else:
            raise ToolError(f"Several sources are loaded {loaded}; pass source_id to pick one, "
                            "so the same votes are never counted twice.")

    # ----------------------------------------------------------------- helpers

    def _provenance(self) -> list[dict]:
        frame = self.con.execute(
            "SELECT source_id, adapter, file_name, file_sha256, row_count, loaded_at, licence "
            "FROM sources WHERE source_id = ?", [self.source_id]).df()
        frame["loaded_at"] = frame["loaded_at"].astype(str)
        return frame.to_dict("records")

    def _scope(self, position: str) -> tuple[str, str]:
        row = self.con.execute("SELECT scope, multi_seat FROM position_scope WHERE position = ?",
                               [position]).fetchone()
        if row is None:
            raise ToolError(f"{position!r} has no scope in config/position_scope.csv, so it is "
                            "not safe to add its votes up. Add a row for it and rebuild.")
        return row[0], row[1]

    def _require_contest(self, year: int, position: str) -> None:
        found = self.con.execute(
            "SELECT COUNT(*) FROM results WHERE source_id = ? AND year = ? AND position = ?",
            [self.source_id, year, position]).fetchone()[0]
        if found:
            return
        positions = [r[0] for r in self.con.execute(
            "SELECT DISTINCT position FROM results WHERE source_id = ? AND year = ? ORDER BY 1",
            [self.source_id, year]).fetchall()]
        if positions:
            raise ToolError(f"No {position!r} race in {year}. Positions in {year}: {positions}")
        years = [r[0] for r in self.con.execute(
            "SELECT DISTINCT year FROM results WHERE source_id = ? ORDER BY 1",
            [self.source_id]).fetchall()]
        raise ToolError(f"No data for {year}. Years loaded: {years}")

    def _area_exists(self, column: str, name: str) -> bool:
        return self.con.execute(f"SELECT 1 FROM results WHERE source_id = ? AND {column} = ? LIMIT 1",
                                [self.source_id, name]).fetchone() is not None

    def _area_spellings(self, column: str, name: str) -> list[str]:
        """Other ways to read a place name, most likely first (see AREA_AFFIXES, REGION_NAMES)."""
        forms = [re.sub(pattern, "", name) for pattern in AREA_AFFIXES.get(column, ())]
        forms = [f for f in forms if f != name] + [name]
        forms += [re.sub(r"[^A-Z0-9]+", " ", f).strip() for f in forms]  # "IV-A" -> "IV A"
        if column == "region":
            forms += [REGION_NAMES[f] for f in forms if f in REGION_NAMES]
        return [f for f in dict.fromkeys(forms) if f and f != name]

    def resolve_area(self, column: str, value: str) -> tuple[str, str | None]:
        """The stored name for a place as people write it, and a note if it was read another way.
        Names that really are stored with the word stay as they are (MOUNTAIN PROVINCE)."""
        name = clean_text(value) or ""
        if self._area_exists(column, name):
            return name, None
        for form in self._area_spellings(column, name):
            if self._area_exists(column, form):
                return form, f"Read {value!r} as {column} {form}."
        return name, None

    def _aggregate(self, year: int, position: str, level: str, region: str | None,
                   province: str | None, city: str | None) -> tuple[pd.DataFrame, list[str], list[str]]:
        """Votes per candidate per area, with race totals, shares and ranks."""
        if level not in LEVEL_COLUMNS:
            raise ToolError(f"level must be one of {list(LEVEL_COLUMNS)}")
        position = clean_text(position) or ""
        self._require_contest(year, position)
        scope, multi_seat = self._scope(position)
        if SCOPE_RANK[level] < SCOPE_RANK[scope]:
            allowed = [lvl for lvl, rank in SCOPE_RANK.items() if rank >= SCOPE_RANK[scope]]
            raise ToolError(f"{position} is decided at {scope} level, so its votes cannot be "
                            f"added up at {level} level (that would merge separate races). "
                            f"Use one of: {allowed}")

        notes = []
        where = ["source_id = ?", "year = ?", "position = ?"]
        params: list = [self.source_id, year, position]
        said_city = bool(city) and bool(re.search(r"\bCITY\b", (clean_text(city) or "")))
        filters = {"region": region, "province": province, "city": city}
        for column, value in list(filters.items()):
            if value:
                name, reading = self.resolve_area(column, value)
                filters[column] = name
                where.append(f"{column} = ?")
                params.append(name)
                notes.append(reading or f"Filtered to {column} = {name}.")
        region, province, city = filters["region"], filters["province"], filters["city"]
        if city and not province:
            chosen = self._refuse_ambiguous_city(year, position, city, said_city=said_city)
            if chosen:  # "Quezon City": the one in NCR, far larger than the towns of that name
                province = chosen
                where.append("province = ?")
                params.append(chosen)
                notes.append(f"Several places are named {city}; read the city as the one in {chosen}, "
                             "by far the largest. Name the province to choose another.")
        if province and not city:
            towns = [r[0] for r in self.con.execute(
                "SELECT DISTINCT province FROM results WHERE source_id = ? AND year = ? AND position = ? "
                "AND city = ? AND is_geographic IS NOT FALSE ORDER BY 1",
                [self.source_id, year, position, province]).fetchall()]
            if towns:
                name = province
                notes.append(f"{name} is also the name of a city or town (in {', '.join(towns)}). These "
                             f"rows are the whole province {name}; if the question meant the city or "
                             "town, ask again naming it.")
        whole_country = level == "national" and not any(filters.values())
        if whole_country:
            notes.append("National totals include overseas and absentee posts.")
        else:
            where.append("is_geographic IS NOT FALSE")
            notes.append("Overseas and absentee posts are left out of area breakdowns.")

        group = LEVEL_COLUMNS[level]
        select_group = "".join(f"{column}, " for column in group)
        frame = self.con.execute(
            f"SELECT {select_group}candidate, mode(party) AS party, SUM(votes) AS votes "
            f"FROM results WHERE {' AND '.join(where)} GROUP BY {select_group}candidate",
            params).df()
        if frame.empty:
            raise ToolError("No rows match those filters. Use find_areas to check area names.")

        frame["votes"] = frame["votes"].astype("int64")
        if group:
            grouped = frame.groupby(group, dropna=False)["votes"]
            frame["race_total_votes"] = grouped.transform("sum")
            frame["rank"] = grouped.rank(method="min", ascending=False).astype(int)
        else:
            frame["race_total_votes"] = frame["votes"].sum()
            frame["rank"] = frame["votes"].rank(method="min", ascending=False).astype(int)
        frame["share_pct"] = (100 * frame["votes"] / frame["race_total_votes"]).round(2)
        frame = frame.sort_values([*group, "rank", "candidate"]).reset_index(drop=True)

        if multi_seat == "yes":
            notes.append("This race fills several seats. share_pct is a share of all votes cast "
                         "in the race; where voters may pick several candidates (as for senator), "
                         "it is not a share of voters.")
        if (frame["race_total_votes"] == 0).any():
            notes.append("Some areas have zero recorded votes; their shares are empty.")
        return frame, group, notes

    def _refuse_ambiguous_city(self, year: int, position: str, name: str,
                               said_city: bool = False) -> str | None:
        """A city name that is also a province, or names towns in several provinces, is a guess
        waiting to happen ("Cebu", "Quezon", "San Jose"): refuse and list the choices.

        "Cebu City" (said_city) rules out the province, and when one place of that name has at
        least three times the votes of any other ("Quezon City"), returns its province instead.
        """
        provinces = [r[0] for r in self.con.execute(
            "SELECT DISTINCT province FROM results WHERE source_id = ? AND year = ? AND position = ? "
            "AND city = ? AND is_geographic IS NOT FALSE ORDER BY 1",
            [self.source_id, year, position, name]).fetchall()]
        is_province = self.con.execute(
            "SELECT 1 FROM results WHERE source_id = ? AND year = ? AND province = ? LIMIT 1",
            [self.source_id, year, name]).fetchone() is not None and not said_city
        if not is_province and len(provinces) <= 1:
            return None
        if said_city and len(provinces) > 1:
            sizes = self.con.execute(
                "SELECT province, SUM(votes) FROM results WHERE source_id = ? AND year = ? AND position = ? "
                "AND city = ? AND is_geographic IS NOT FALSE GROUP BY 1 ORDER BY 2 DESC",
                [self.source_id, year, position, name]).fetchall()
            if len(sizes) > 1 and sizes[0][1] >= 3 * max(sizes[1][1], 1):
                return sizes[0][0]
        options = ([f"the province {name} (level=province, province={name})"] if is_province else [])
        options += [f"the city or town {name} in {p} (province={p}, city={name})" for p in provinces]
        title = name.title()
        human = ([f"the province of {title}"] if is_province else []) + \
            ([f"the city or town of {title} in " + ", ".join(p.title().replace("Ncr", "NCR") for p in provinces)]
             if provinces else [])
        raise ToolError(f"AMBIGUOUS: {name} could mean " + "; ".join(options) + ". Do not pick one "
                        f"and do not call another tool: reply to the user with a question such as "
                        f"\"Do you mean {' or '.join(human)}?\"")

    def province_reading_conflict(self, year: int, position: str, province: str) -> str | None:
        """"Quezon": the province, or Quezon City? Only worth asking when it changes the answer.

        For a national race, returns an AMBIGUOUS message when a city or town with the
        province's name had a different leader than the province as a whole, else None.
        Cebu (Marcos led the province and Cebu City) passes; Quezon (Robredo led the
        province, Marcos led Quezon City) does not.
        """
        name, position = clean_text(province) or "", clean_text(position) or ""
        try:
            scope, _ = self._scope(position)
        except ToolError:
            return None
        if scope != "national":
            return None  # a governor's race in "Quezon" can only mean the province
        base = ("FROM results WHERE source_id = ? AND year = ? AND position = ? "
                "AND is_geographic IS NOT FALSE")
        params = [self.source_id, year, position, name]
        whole = self.con.execute(
            f"SELECT arg_max(candidate, votes) FROM (SELECT candidate, SUM(votes) AS votes {base} "
            "AND province = ? GROUP BY 1)", params).fetchone()[0]
        if whole is None:
            return None
        places = self.con.execute(
            f"SELECT province, arg_max(candidate, votes) FROM (SELECT province, candidate, "
            f"SUM(votes) AS votes {base} AND city = ? GROUP BY 1, 2) GROUP BY 1 ORDER BY 1",
            params).fetchall()
        if all(leader == whole for _, leader in places):
            return None
        title = name.title()
        options = [f"the province {name} (level=province, province={name}): {whole} led"]
        options += [f"the city or town {name} in {p} (province={p}, city={name}): {leader} led"
                    for p, leader in places]
        by_leader: dict[str, list[str]] = {}
        for p, leader in places:
            by_leader.setdefault(leader, []).append(p.title().replace("Ncr", "NCR"))
        towns = "; ".join(f"in {', '.join(ps)} ({display_name(leader)} led)" for leader, ps in by_leader.items())
        human = f"the province of {title} ({display_name(whole)} led) or the city or town of {title} {towns}"
        return (f"AMBIGUOUS: {name} could mean " + "; ".join(options) + ". The leader depends on "
                f"which, so do not pick one and do not call another tool: reply to the user with a "
                f"question such as \"Do you mean {human}?\"")

    # ------------------------------------------------------------------- tools

    def list_contests(self, year: int | None = None) -> ToolResult:
        """List the races loaded: year, position, scope, candidate count and localities.

        Use this first to see what years and positions exist. total_votes for local
        positions is a sum over many separate races and is only a size guide.
        """
        where, params = "r.source_id = ?", [self.source_id]
        if year is not None:
            where += " AND r.year = ?"
            params.append(year)
        frame = self.con.execute(f"""
            SELECT r.year, r.position, s.scope, s.multi_seat,
                   COUNT(DISTINCT r.candidate) AS candidates,
                   COUNT(DISTINCT coalesce(r.province, '') || '|' || coalesce(r.city, '')) AS localities,
                   SUM(r.votes) AS total_votes
            FROM results r LEFT JOIN position_scope s USING (position)
            WHERE {where} GROUP BY ALL ORDER BY r.year, r.position""", params).df()
        return ToolResult("list_contests", {"year": year}, frame,
                          ["scope says how far one race reaches; empty scope means the "
                           "position is not configured yet."], self._provenance())

    def contest_results(self, year: int, position: str, level: str = "national",
                        region: str | None = None, province: str | None = None,
                        city: str | None = None, top_n: int = 10) -> ToolResult:
        """Votes, share and rank for each candidate in one race, at one geographic level.

        level: national, region, province, district or city. A race can be broken down
        to finer levels than the one it is decided at, never coarser. Filters (region,
        province, city) narrow the rows before adding up. top_n limits candidates per area.
        """
        frame, group, notes = self._aggregate(year, position, level, region, province, city)
        if top_n:
            frame = frame[frame["rank"] <= top_n].reset_index(drop=True)
        args = {"year": year, "position": position, "level": level, "region": region,
                "province": province, "city": city, "top_n": top_n}
        columns = [*group, "rank", "candidate", "party", "votes", "share_pct", "race_total_votes"]
        return ToolResult("contest_results", args, frame[columns], notes, self._provenance())

    def winners_by_area(self, year: int, position: str, level: str = "province",
                        region: str | None = None, province: str | None = None,
                        leader: str | None = None) -> ToolResult:
        """The leading candidate in each area, with the runner-up and the margin.

        Single-seat races only (president, governor, mayor and so on). margin_pct is
        the gap between first and second place as a share of all votes in the area.
        leader (a last name) keeps only the areas that candidate led. The notes always
        count how many areas each candidate led, even when the rows are cut short.
        """
        position = clean_text(position) or ""
        self._require_contest(year, position)
        if self._scope(position)[1] != "no":
            raise ToolError(f"{position} elects several people, so a single winner per area "
                            "does not apply. Use contest_results instead.")
        frame, group, notes = self._aggregate(year, position, level, region, province, None)
        keys = group or ["_all"]
        if not group:
            frame["_all"] = "NATIONAL"
        ordered = frame.sort_values([*keys, "votes"], ascending=[*[True] * len(keys), False])
        first = ordered.groupby(keys, dropna=False).nth(0).set_index(keys)
        second = ordered.groupby(keys, dropna=False).nth(1).set_index(keys)
        out = pd.DataFrame({
            "leader": first["candidate"],
            "leader_party": first["party"],
            "leader_votes": first["votes"],
            "leader_share_pct": first["share_pct"],
            "runner_up": second["candidate"].reindex(first.index),
            "runner_up_votes": second["votes"].reindex(first.index),
            "race_total_votes": first["race_total_votes"],
        })
        gap = out["leader_votes"] - out["runner_up_votes"].fillna(0)
        out["margin_pct"] = (100 * gap / out["race_total_votes"]).round(2)
        out["tie"] = gap == 0
        out = out.reset_index()
        if not group:
            out = out.drop(columns="_all")
        if out["tie"].any():
            notes.append("At least one area is a tie on these numbers.")
        if group:
            tally = out["leader"].value_counts()
            notes.insert(0, f"Areas led, out of {len(out)}: "
                         + "; ".join(f"{name} {count}" for name, count in tally.items()) + ".")
        if leader:
            last = clean_text(leader) or ""
            out = out[out["leader"].str.startswith(f"{last},")].reset_index(drop=True)
            if group:
                names = out[group[-1]].astype(str).tolist()
                notes.insert(1, f"{last} led {len(out)} areas: {', '.join(names) or 'none'}.")
        args = {"year": year, "position": position, "level": level, "region": region,
                "province": province, "leader": leader}
        return ToolResult("winners_by_area", args, out, notes, self._provenance())

    def candidate_history(self, last_name: str, first_name: str | None = None) -> ToolResult:
        """Every race a candidate appears in: area, votes, share and rank in that race.

        Matching is by last name, plus the start of the first name if given. Different
        people can share a name, so check the positions and places before relying on it.
        """
        last = clean_text(last_name) or ""
        where = "source_id = ? AND (last_name = ? OR candidate LIKE ? ESCAPE '\\')"
        params: list = [self.source_id, last, _like_prefix(f"{last},")]
        if first_name:
            where += " AND candidate LIKE ? ESCAPE '\\'"
            params.append(f"%, {_escape_like(clean_text(first_name) or '')}%")
        matches = self.con.execute(
            f"SELECT DISTINCT year, position, candidate FROM results WHERE {where} "
            "ORDER BY year, position, candidate", params).df()
        notes = []
        if matches.empty:
            raise ToolError(f"No candidate with last name {last!r}"
                            + (f" and first name {first_name!r}" if first_name else "") + ".")
        if len(matches) > MAX_HISTORY_CONTESTS:
            notes.append(f"{len(matches)} matches; showing the first {MAX_HISTORY_CONTESTS}. "
                         "Add first_name to narrow it down.")
            matches = matches.head(MAX_HISTORY_CONTESTS)

        frames = []
        for match in matches.itertuples(index=False):
            try:
                scope, multi_seat = self._scope(match.position)
            except ToolError:
                notes.append(f"Skipped {match.year} {match.position}: no scope configured.")
                continue
            frames.append(self._race_rows(int(match.year), match.position, match.candidate,
                                          scope).assign(multi_seat=multi_seat))
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(frame) > MAX_HISTORY_ROWS:
            notes.append(f"{len(frame)} races found; showing the first {MAX_HISTORY_ROWS}. "
                         "Common names match many different people: add first_name.")
            frame = frame.head(MAX_HISTORY_ROWS)
        notes.append("For races with several seats, compare rank with the number of seats.")
        return ToolResult("candidate_history", {"last_name": last_name, "first_name": first_name},
                          frame, notes, self._provenance())

    def _race_rows(self, year: int, position: str, candidate: str, scope: str) -> pd.DataFrame:
        """The candidate's votes, share and rank in every race of this contest they ran in.

        Ranking happens in SQL with window functions, so a name that appears in
        thousands of local races stays fast.
        """
        columns = LEVEL_COLUMNS[scope]
        base = [self.source_id, year, position]
        if columns:
            geo = " AND is_geographic IS NOT FALSE"
            join = " AND ".join(f"r.{c} IS NOT DISTINCT FROM races.{c}" for c in columns)
            race_cols = ", ".join(f"r.{c}" for c in columns)
            partition = f"PARTITION BY {', '.join(columns)}"
            area = " || ' / ' || ".join(f"coalesce({c}, '?')" for c in columns)
            sql = f"""
                WITH races AS (
                    SELECT DISTINCT {', '.join(columns)} FROM results
                    WHERE source_id = ? AND year = ? AND position = ? AND candidate = ?{geo}),
                agg AS (
                    SELECT {race_cols}, r.candidate, SUM(r.votes) AS votes
                    FROM results r JOIN races ON {join}
                    WHERE r.source_id = ? AND r.year = ? AND r.position = ?
                      AND r.is_geographic IS NOT FALSE
                    GROUP BY ALL)"""
            params = [*base, candidate, *base]
        else:
            partition, area = "", "'NATIONAL'"
            sql = """
                WITH agg AS (
                    SELECT candidate, SUM(votes) AS votes FROM results
                    WHERE source_id = ? AND year = ? AND position = ? GROUP BY candidate)"""
            params = base
        sql += f"""
            SELECT {area} AS area, votes,
                   RANK() OVER ({partition} ORDER BY votes DESC) AS rank,
                   SUM(votes) OVER ({partition}) AS race_total,
                   COUNT(*) OVER ({partition}) AS candidates_in_race,
                   candidate
            FROM agg QUALIFY candidate = ? ORDER BY area"""
        frame = self.con.execute(sql, [*params, candidate]).df()
        total = frame["race_total"].astype("float")
        frame["share_pct"] = (100 * frame["votes"] / total.where(total > 0)).round(2)
        frame.insert(0, "year", year)
        frame.insert(1, "position", position)
        return frame[["year", "position", "candidate", "area", "votes", "share_pct", "rank",
                      "candidates_in_race"]].astype({"votes": "int64", "rank": "int64",
                                                     "candidates_in_race": "int64"})

    def candidate_swing(self, last_name: str, year_a: int, position_a: str, year_b: int,
                        position_b: str, level: str = "province", first_name: str | None = None,
                        region: str | None = None) -> ToolResult:
        """How one candidate's share of the vote changed, area by area, between two races.

        Give the candidate's last name (plus the start of the first name if several people
        share it) and two races, e.g. 2016 VICE PRESIDENT then 2022 PRESIDENT. share_a and
        share_b are the candidate's share of each area's votes in race A and race B;
        change_pts is share_b minus share_a in percentage points. Rows are sorted by the
        size of the change, biggest first.
        """
        last = clean_text(last_name) or ""
        first = clean_text(first_name) if first_name else None
        sides, notes = [], []
        for tag, year, position in (("a", year_a, position_a), ("b", year_b, position_b)):
            frame, group, race_notes = self._aggregate(year, position, level, region, None, None)
            notes += [n for n in race_notes if n not in notes and not n.startswith("This race fills")]
            match = frame["candidate"].str.startswith(f"{last},")
            if first:
                match &= frame["candidate"].str.contains(f", {first}", regex=False)
            names = sorted(frame.loc[match, "candidate"].unique())
            position = clean_text(position)
            if not names:
                top = frame.sort_values("votes", ascending=False)["candidate"].drop_duplicates().head(8)
                raise ToolError(f"No candidate {last!r} in the {year} {position} race. "
                                f"Leading candidates there: {list(top)}")
            if len(names) > 1:
                raise ToolError(f"Several candidates match {last!r} in the {year} {position} race: "
                                f"{names}. Add first_name.")
            notes.append(f"Race {tag.upper()}: {year} {position}, candidate {names[0]}.")
            side = frame.loc[match, [*group, "votes", "share_pct", "rank"]]
            sides.append(side.rename(columns={"votes": f"votes_{tag}", "share_pct": f"share_{tag}",
                                              "rank": f"rank_{tag}"}))
        if group:
            frame = sides[0].merge(sides[1], on=group, how="outer")
        else:
            frame = pd.concat([sides[0].reset_index(drop=True), sides[1].reset_index(drop=True)], axis=1)
        frame["change_pts"] = (frame["share_b"] - frame["share_a"]).round(2)
        frame = (frame.assign(_size=frame["change_pts"].abs())
                 .sort_values("_size", ascending=False, na_position="last").drop(columns="_size")
                 .reset_index(drop=True))
        if clean_text(position_a) != clean_text(position_b):
            notes.append("These are different races, so the change compares the candidate's standing "
                         "in each, not like-for-like contests.")
        only_one = frame[frame["change_pts"].isna()]
        if len(only_one) and group:
            names = only_one[group[-1]].astype(str).tolist()
            notes.append(f"{len(only_one)} areas appear in only one race (new or renamed areas): "
                         f"{names[:10]}")
        moved = frame.dropna(subset=["change_pts"])
        if group and len(moved) > 1:
            up, down = moved.loc[moved["change_pts"].idxmax()], moved.loc[moved["change_pts"].idxmin()]
            notes.append(f"Largest rise: {up[group[-1]]} ({up['change_pts']:+.2f} points); "
                         f"largest fall: {down[group[-1]]} ({down['change_pts']:+.2f} points).")
        args = {"last_name": last_name, "first_name": first_name, "year_a": year_a,
                "position_a": position_a, "year_b": year_b, "position_b": position_b,
                "level": level, "region": region}
        return ToolResult("candidate_swing", args, frame, notes, self._provenance())

    def _one_candidate(self, frame: pd.DataFrame, last_name: str, year: int, position: str) -> str:
        last = clean_text(last_name) or ""
        names = sorted(frame.loc[frame["candidate"].str.startswith(f"{last},"), "candidate"].unique())
        if not names:
            top = frame.groupby("candidate")["votes"].sum().sort_values(ascending=False).head(8)
            raise ToolError(f"No candidate {last!r} in the {year} {position} race. "
                            f"Leading candidates there: {list(top.index)}")
        if len(names) > 1:
            raise ToolError(f"Several candidates match {last!r} in the {year} {position} race: {names}.")
        return names[0]

    def scenario_swing(self, year: int, position: str, gainer: str, loser: str, points: float,
                       level: str = "province", region: str | None = None) -> ToolResult:
        """What if `points` percentage points of the vote moved from one candidate to another in
        every area? A uniform-swing scenario on past results.

        gainer and loser are last names. In each area the swing moves points% of that area's
        votes from the loser to the gainer (never more than the loser had); everyone else is
        unchanged. Rows show the leader before and after, and swing_to_flip_pts: the swing
        the gainer would need to lead that area. Flipped areas come first, then the closest.
        """
        position = clean_text(position) or ""
        self._require_contest(year, position)
        if self._scope(position)[1] != "no":
            raise ToolError(f"{position} elects several people, so a single leader per area "
                            "does not apply. Use contest_results instead.")
        if not -50 <= points <= 50:
            raise ToolError("points must be between -50 and 50.")
        frame, group, notes = self._aggregate(year, position, level, region, None, None)
        gain = self._one_candidate(frame, gainer, year, position)
        lose = self._one_candidate(frame, loser, year, position)
        if gain == lose:
            raise ToolError("gainer and loser must be different candidates.")
        keys = group or ["_all"]
        if not group:
            frame["_all"] = "NATIONAL"

        rows = []
        for area, votes in frame.groupby(keys, dropna=False):
            area = area if isinstance(area, tuple) else (area,)
            by_name = votes.set_index("candidate")["votes"].astype(float)
            total = float(votes["race_total_votes"].iloc[0])
            g, l = by_name.get(gain, 0.0), by_name.get(lose, 0.0)
            shift = points / 100 * total
            shift = min(shift, l) if shift >= 0 else -min(-shift, g)
            after = by_name.copy()
            after[gain], after[lose] = g + shift, l - shift
            others = by_name.drop([n for n in (gain, lose) if n in by_name.index])
            best_other = float(others.max()) if len(others) else 0.0
            needed = max(best_other - g, (l - g) / 2)  # votes the gainer must take to lead
            to_flip = None if needed < 0 or total == 0 else (
                round(100 * needed / total + 0.005, 2) if needed < l else float("nan"))
            share = (lambda v: round(100 * v / total, 2)) if total else (lambda v: None)
            rows.append({**dict(zip(keys, area)),
                         "leader_before": by_name.idxmax(), "leader_after": after.idxmax(),
                         "gainer_share_before": share(g), "gainer_share_after": share(g + shift),
                         "loser_share_before": share(l), "loser_share_after": share(l - shift),
                         "swing_to_flip_pts": to_flip})
        out = pd.DataFrame(rows)
        out["flipped"] = out["leader_before"] != out["leader_after"]
        out = (out.sort_values(["flipped", "swing_to_flip_pts"], ascending=[False, True], na_position="last")
               .reset_index(drop=True))
        if not group:
            out = out.drop(columns="_all")

        direction = f"from {lose} to {gain}" if points >= 0 else f"from {gain} to {lose}"
        flipped = out[out["flipped"]]
        where = (", ".join(flipped[group[-1]].astype(str)) if group else "the national result") or "none"
        changed = (f"{len(flipped)} {'area changes' if len(flipped) == 1 else 'areas change'}" if group
                   else ("the national leader changes" if len(flipped) else "no change of national leader"))
        notes = [f"Uniform swing of {abs(points)} points {direction}: {changed} ({where})."] + notes
        if group:
            before = out["leader_before"].value_counts()
            after = out["leader_after"].value_counts()
            notes.append("Areas led before: " + "; ".join(f"{n} {c}" for n, c in before.items())
                         + ". After: " + "; ".join(f"{n} {c}" for n, c in after.items()) + ".")
            nearest = out[(~out["flipped"]) & out["swing_to_flip_pts"].notna()].head(5)
            if len(nearest):
                notes.append(f"Closest areas {gain} does not yet lead: " + "; ".join(
                    f"{r[group[-1]]} at {r['swing_to_flip_pts']} points" for _, r in nearest.iterrows()) + ".")
        notes.append("Uniform swing assumes every area moves by the same points. Real swings vary a "
                     "lot from area to area (see candidate_swing), so treat this as a what-if.")
        args = {"year": year, "position": position, "gainer": gainer, "loser": loser,
                "points": points, "level": level, "region": region}
        return ToolResult("scenario_swing", args, out, notes, self._provenance())

    def find_areas(self, query: str, year: int | None = None) -> ToolResult:
        """Find region, province and city names that contain the query text.

        Use it to get the exact spelling before calling the other tools.
        """
        text = clean_text(query) or ""
        notes = []
        readings = [text] + [f for column in ("province", "city", "region")
                             for f in self._area_spellings(column, text)]
        for reading in dict.fromkeys(readings):  # "Quezon Province" finds QUEZON, not MOUNTAIN PROVINCE
            pattern = f"%{_escape_like(reading)}%"
            where = ("source_id = ? AND is_geographic IS NOT FALSE AND (province LIKE ? ESCAPE '\\' "
                     "OR city LIKE ? ESCAPE '\\' OR region LIKE ? ESCAPE '\\')")
            params: list = [self.source_id, pattern, pattern, pattern]
            if year is not None:
                where += " AND year = ?"
                params.append(year)
            frame = self.con.execute(f"""
                SELECT region, province, city, MIN(year) AS first_year, MAX(year) AS last_year,
                       COUNT(DISTINCT year) AS years
                FROM results WHERE {where}
                GROUP BY region, province, city ORDER BY province, city LIMIT 50""", params).df()
            if not frame.empty:
                if reading != text:
                    notes.append(f"Nothing contains {text!r}; these are the places matching {reading!r}.")
                break
        if frame.empty:
            names = [r[0] for r in self.con.execute("""
                SELECT DISTINCT name FROM (
                    SELECT province AS name FROM results WHERE source_id = ?
                    UNION SELECT city FROM results WHERE source_id = ?) WHERE name IS NOT NULL""",
                [self.source_id, self.source_id]).fetchall()]
            close = difflib.get_close_matches(text, names, n=5, cutoff=0.6)
            notes.append(f"No area contains {text!r}. Closest names: {close}")
        elif len(frame) == 50:
            notes.append("Showing the first 50 matches; use a longer query.")
        return ToolResult("find_areas", {"query": query, "year": year}, frame, notes,
                          self._provenance())


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _like_prefix(text: str) -> str:
    return f"{_escape_like(text)}%"
