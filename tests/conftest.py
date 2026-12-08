"""A small synthetic file in OpenHalalan's layout. Every name in it is made up."""

from pathlib import Path

import pandas as pd
import pytest

from workbench import db
from workbench.sources import openhalalan

ROOT = Path(__file__).resolve().parents[1]

LOCALITIES = [  # region, province, city, is_geographic
    ("REGION VII", "CEBU", "CEBU CITY", "True"),
    ("REGION VII", "CEBU", "CARCAR", "True"),
    ("REGION VI", "ANTIQUE", "SAN JOSE", "True"),
    ("REGION VI", "ANTIQUE", "SIBALOM", "True"),
    ("REGION IV-A", "BATANGAS", "SAN JOSE", "True"),  # same city name, other province
    (None, "AMERICAS", "AGANA", "False"),              # overseas post
]

PRESIDENT_2022 = {  # candidate -> votes per locality, in LOCALITIES order
    ("ALPHA, ANA", "PARTY ONE"): [500, 200, 100, 80, 300, 60],
    ("BRAVO, BEN", "PARTY TWO"): [300, 100, 250, 90, 200, 40],
    ("CHARLIE, CARL", "PEOPLE&AMP;APOS;S PARTY"): [50, 20, 10, 5, 40, 5],
}
SENATOR_2019 = {
    ("DELTA, DINA", "PARTY ONE"): [400, 150, 90, 60, 250, 30],
    ("ECHO, ED", "PARTY TWO"): [350, 140, 100, 50, 240, 30],
    ("FOX, FAY", "PARTY THREE"): [300, 160, 80, 40, 200, 20],
}
GOVERNOR_2022 = {  # province -> {candidate: {city: votes}}
    "CEBU": {"GOLF, GIA": {"CEBU CITY": 600, "CARCAR": 250},
             "HOTEL, HAL": {"CEBU CITY": 200, "CARCAR": 50}},
    "ANTIQUE": {"INDIA, IAN": {"SAN JOSE": 200, "SIBALOM": 100},
                "JULIET, JO": {"SAN JOSE": 150, "SIBALOM": 75}},
    "BATANGAS": {"KILO, KAY": {"SAN JOSE": 300}, "LIMA, LEO": {"SAN JOSE": 300}},  # a tie
}


def _row(year, position, region, province, city, candidate, party, votes, geo, district=None):
    last, first = candidate.split(", ")
    return {"year": year, "position": position, "region": region, "province": province,
            "city": city, "district": district, "candidate_name": candidate,
            "last_name": last, "first_name": first, "middle_name": None, "party": party,
            "reported_party": party, "votes": votes, "is_geographic": geo}


def synthetic_rows() -> list[dict]:
    rows = []
    for year, position, table in [(2022, "PRESIDENT", PRESIDENT_2022),
                                  (2019, "SENATOR", SENATOR_2019)]:
        for (candidate, party), votes in table.items():
            for (region, province, city, geo), v in zip(LOCALITIES, votes):
                rows.append(_row(year, position, region, province, city, candidate, party, v, geo))
    regions = {province: region for region, province, _, _ in LOCALITIES}
    for province, races in GOVERNOR_2022.items():
        for candidate, by_city in races.items():
            for city, v in by_city.items():
                rows.append(_row(2022, "GOVERNOR", regions[province], province, city,
                                 candidate, "PARTY ONE", v, "True"))
    for candidate in ["MIKE, MO", "NOVEMBER, NED"]:  # a postponed race: zero votes
        rows.append(_row(2025, "BARMM MEMBER OF PARLIAMENT", "BARMM", "MAGUINDANAO DEL NORTE",
                         "DATU ODIN SINSUAT", candidate, "PARTY ONE", 0, "True", district="1ST"))
    return rows


@pytest.fixture
def openhalalan_file(tmp_path) -> Path:
    path = tmp_path / "NLE_Vote_Counts_test.csv.gz"
    pd.DataFrame(synthetic_rows()).to_csv(path, index=False)
    return path


@pytest.fixture
def loaded(tmp_path, openhalalan_file):
    con = db.connect(tmp_path / "test.duckdb")
    db.load_position_scope(con, ROOT / "config" / "position_scope.csv")
    table = openhalalan.read(openhalalan_file)
    db.load_results(con, table, source_id="openhalalan:test", adapter="openhalalan",
                    file_path=openhalalan_file, licence=openhalalan.LICENCE)
    yield con
    con.close()
