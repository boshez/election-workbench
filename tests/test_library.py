"""Offline tests for the document library and cited answers.

Fake embeddings carry no meaning, so these tests lean on keyword search; the real
embedding model is exercised on first use on a machine that can download it.
Every document here is invented, for an imaginary country coded TL.
"""

import csv
import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from workbench import library_cli
from workbench.answer import ask, check_citations
from workbench.library import Library, build_where

RULES = """TESTLAND ELECTION RULES

Each voter may vote for up to 12 senators. Resolution No. 9999 sets the canvass timeline:
municipal boards finish within three days, provincial boards within five days."""

POLLSTER = """Pollster Alpha methodology note.
Pollster Alpha uses face-to-face interviews of 1,200 adults. The margin of error is plus or
minus 3 percentage points at the 95 percent confidence level."""


def make_pdf(path, text):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.1, 0.9, text, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


@pytest.fixture
def lib_dir(tmp_path):
    folder = tmp_path / "library"
    folder.mkdir()
    (folder / "rules.md").write_text(RULES)
    (folder / "pollster_alpha.txt").write_text(POLLSTER)
    make_pdf(folder / "old_statute.pdf",
             "The 1987 testing statute requires precinct counts to be posted publicly.")
    (folder / "notes.docx").write_bytes(b"not really a docx")
    (folder / "empty.txt").write_text("   ")
    with open(folder / "catalog.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "title", "country", "year", "doc_type", "source_url", "notes"])
        writer.writerow(["rules.md", "Testland election rules", "TL", "2022", "law", "https://example.org/rules", ""])
        writer.writerow(["pollster_alpha.txt", "Pollster Alpha methods", "TL", "2024", "methodology", "", ""])
    return folder


@pytest.fixture
def library(tmp_path, lib_dir):
    lib = Library(tmp_path / "index", embeddings="fake")
    lib.ingest(lib_dir)
    return lib


def statuses(report):
    return {row["file"]: row["status"] for row in report.rows}


# ---------------------------------------------------------------------- ingest

def test_ingest_reports_every_file(tmp_path, lib_dir):
    lib = Library(tmp_path / "index", embeddings="fake")
    report = lib.ingest(lib_dir)
    assert statuses(report) == {"empty.txt": "no text", "notes.docx": "skipped",
                                "old_statute.pdf": "added", "pollster_alpha.txt": "added",
                                "rules.md": "added"}
    pdf_row = next(r for r in report.rows if r["file"] == "old_statute.pdf")
    assert "not in catalog.csv" in pdf_row["note"]
    with open(lib_dir / "catalog.csv", newline="") as handle:
        catalog = {row["file"]: row for row in csv.DictReader(handle)}
    assert catalog["rules.md"]["country"] == "TL"          # filled rows kept as they were
    assert catalog["old_statute.pdf"]["title"] == "old statute"  # blank row added for the new file


def test_reingest_skips_unchanged_and_replaces_or_removes_changed(library, lib_dir):
    assert set(statuses(library.ingest(lib_dir)).values()) <= {"unchanged", "skipped", "no text"}
    before = library.count()
    (lib_dir / "rules.md").write_text(RULES + "\nAmended: seven days for provincial boards.")
    (lib_dir / "pollster_alpha.txt").unlink()
    report = statuses(library.ingest(lib_dir))
    assert report["rules.md"] == "replaced" and report["pollster_alpha.txt"] == "removed"
    assert library.count() < before
    assert all(h.metadata["file"] != "pollster_alpha.txt" for h in library.search("margin of error"))


def test_index_remembers_its_embedding_model(tmp_path, library):
    with pytest.raises(RuntimeError, match="built with 'fake'"):
        Library(tmp_path / "index", embeddings="fastembed:BAAI/bge-small-en-v1.5")


# ---------------------------------------------------------------------- search

def test_keyword_search_finds_exact_terms(library):
    top = library.search("What does Resolution No. 9999 say?")[0]
    assert top.metadata["file"] == "rules.md"
    assert top.keyword_score and top.keyword_score > 0


def test_pdf_hits_carry_page_numbers(library):
    hit = next(h for h in library.search("precinct counts posted publicly")
               if h.metadata["file"] == "old_statute.pdf")
    assert hit.metadata["page"] == 1
    assert hit.label() == "old_statute, p. 1"


def test_filters_narrow_the_search(library):
    assert {h.metadata["file"] for h in library.search("interviews", country="TL")} <= {
        "rules.md", "pollster_alpha.txt"}
    assert library.search("interviews", country="XX") == []
    assert {h.metadata["file"] for h in library.search("rules", year_from=2023)} == {"pollster_alpha.txt"}
    assert build_where() is None
    assert build_where(country="ph", year_to=2022) == {"$and": [{"country_PH": True}, {"year": {"$lte": 2022}}]}


def test_refresh_applies_catalog_edits_without_reindexing(library, lib_dir):
    assert library.search("precinct", country="TL", k=10) and all(
        h.metadata["file"] != "old_statute.pdf" for h in library.search("precinct", country="TL", k=10))
    rows = list(csv.DictReader(open(lib_dir / "catalog.csv", newline="")))
    for row in rows:
        if row["file"] == "old_statute.pdf":
            row.update(country="TL", year="1987", title="Testing statute 1987")
    with open(lib_dir / "catalog.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert library.refresh_metadata(lib_dir) > 0
    hit = library.search("precinct counts", country="TL", year_to=1990)[0]
    assert hit.metadata["file"] == "old_statute.pdf" and hit.label() == "Testing statute 1987, p. 1"


# --------------------------------------------------------------------- answers

def test_check_citations():
    valid, invalid, uncited = check_citations(
        "Voters pick up to 12 senators [1]. Boards finish in five days [1][4]. This sentence has no source at all.", 3)
    assert valid == [1] and invalid == [4] and uncited == 1


def test_cited_answer_lists_its_sources(library, tmp_path):
    model = FakeListChatModel(responses=["Each voter may vote for up to 12 senators [1]."])
    answer = ask(library, "How many senators can a voter pick?", model=model,
                 model_name="fake", log_path=tmp_path / "log.jsonl", country="TL")
    assert answer.status == "answered"
    assert answer.sources[0]["n"] == 1 and answer.sources[0]["file"]
    assert "Sources:" in answer.render()
    logged = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])
    assert logged["status"] == "answered" and logged["retrieved"]


def test_not_found_unsupported_and_bad_citations(library, tmp_path):
    log = tmp_path / "log.jsonl"
    not_found = ask(library, "Who won in 2031?", log_path=log, model_name="fake",
                    model=FakeListChatModel(responses=["NOT FOUND. The excerpts cover no 2031 results."]))
    assert not_found.status == "not_found" and not_found.sources == []

    unsupported = ask(library, "How many senators?", log_path=log, model_name="fake",
                      model=FakeListChatModel(responses=["Twelve senators are elected each time."]))
    assert unsupported.status == "unsupported"
    assert unsupported.render().startswith("WARNING")

    bad = ask(library, "How many senators?", log_path=log, model_name="fake",
              model=FakeListChatModel(responses=["Up to 12 senators [1], per the rules [42]."]))
    assert bad.status == "answered" and bad.invalid_citations == [42]


def test_no_documents_means_no_model_call(library, tmp_path):
    class Exploding:
        def invoke(self, *_):
            raise AssertionError("the model should not be called")

    answer = ask(library, "Anything?", model=Exploding(), model_name="fake",
                 log_path=tmp_path / "log.jsonl", country="XX")
    assert answer.status == "no_documents"


# ------------------------------------------------------------------------- cli

def test_cli_ingest_search_and_eval(tmp_path, lib_dir, capsys):
    base = ["--library-dir", str(lib_dir), "--index-dir", str(tmp_path / "cli_index"),
            "--embeddings", "fake"]
    assert library_cli.main([*base, "ingest"]) == 0
    out = capsys.readouterr().out
    assert "old_statute.pdf" in out.split("no country or year")[-1]  # the one file without a row
    assert "rules.md" not in out.split("no country or year")[-1]
    assert library_cli.main([*base, "search", "Resolution No. 9999", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "rules.md" in out and "Testland election rules" in out

    golden = tmp_path / "golden.csv"
    golden.write_text("question,expected_file,expected_page,expected_phrase,country,year_from,year_to,should_find,notes\n"
                      "What does Resolution No. 9999 set?,rules.md,,canvass timeline,TL,,,yes,\n"
                      "What is the margin of error for Pollster Alpha?,pollster_alpha.txt,,,,,,yes,\n"
                      "What is the margin of error for Pollster Alpha?,pollster_alpha.txt,,a phrase that is nowhere,,,,yes,\n")
    assert library_cli.main([*base, "eval", "--golden", str(golden)]) == 0
    out = capsys.readouterr().out
    assert "2/3 (67%)" in out and "MISSED" in out  # the phrase must be in the passage itself


def test_fastembed_wrapper_returns_plain_lists(monkeypatch):
    import numpy as np
    import fastembed
    from workbench import library as lib

    class StandIn:
        def __init__(self, model_name):
            self.model_name = model_name

        def passage_embed(self, texts):
            return (np.array([1.0, 0.0], dtype=np.float32) for _ in texts)

        def query_embed(self, text):
            return iter([np.array([0.0, 1.0], dtype=np.float32)])

    monkeypatch.setattr(fastembed, "TextEmbedding", StandIn)
    embeddings = lib.make_embeddings("fastembed:some-model")
    assert embeddings.embed_documents(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert embeddings.embed_query("q") == [0.0, 1.0]
    with pytest.raises(ValueError):
        lib.make_embeddings("openai")


def test_keyword_search_works_in_a_one_document_library(tmp_path):
    folder = tmp_path / "solo"
    folder.mkdir()
    (folder / "rules.md").write_text(RULES)
    lib = Library(tmp_path / "solo_index", embeddings="fake")
    lib.ingest(folder)
    hit = lib.search("Resolution 9999")[0]
    assert hit.keyword_score is not None
    assert all(h.keyword_score is None for h in lib.search("zzzz unrelated qqqq"))


def test_a_document_can_cover_several_countries(library, lib_dir):
    rows = list(csv.DictReader(open(lib_dir / "catalog.csv", newline="")))
    for row in rows:
        if row["file"] == "rules.md":
            row["country"] = "TL; xx"
    with open(lib_dir / "catalog.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    library.refresh_metadata(lib_dir)
    for code in ["TL", "XX"]:
        assert "rules.md" in {h.metadata["file"] for h in library.search("Resolution 9999", country=code)}
    assert library.search("Resolution 9999", country="TL")[0].metadata["country"] == "TL;XX"

    for row in rows:
        if row["file"] == "rules.md":
            row["country"] = "TL"
    with open(lib_dir / "catalog.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    library.refresh_metadata(lib_dir)  # removing a country must remove its flag too
    assert "rules.md" not in {h.metadata["file"] for h in library.search("Resolution 9999", country="XX")}


GUIDE = """# Testland Guide

Intro about the cultural index. The cultural index is useful.

## Step 1: Decide what you are testing against

Start with poll movements as the target.

## Budget

Running costs are small.
"""


def test_heading_chunker_keeps_each_section_title(tmp_path):
    folder = tmp_path / "md"
    folder.mkdir()
    (folder / "guide.md").write_text(GUIDE)
    lib = Library(tmp_path / "idx", embeddings="fake")
    lib.ingest(folder)
    got = lib.store.get(include=["documents", "metadatas"])
    target = next(text for text in got["documents"] if "poll movements" in text)
    assert target.startswith("[Testland Guide > Step 1: Decide what you are testing against]")
    assert len(set(got["ids"])) == len(got["ids"]) == 3
    hit = lib.search("what are you testing against")[0]
    assert hit.label() == 'guide, section "Step 1: Decide what you are testing against"'


def test_switching_chunker_resplits_unchanged_files(tmp_path):
    folder = tmp_path / "md"
    folder.mkdir()
    (folder / "guide.md").write_text(GUIDE)
    index = tmp_path / "idx"
    Library(index, "fake", "plain").ingest(folder)
    headings = Library(index, "fake", "headings")
    first = headings.ingest(folder).rows[0]
    assert first["status"] == "replaced" and "re-split with headings-1" in first["note"]
    assert statuses(headings.ingest(folder))["guide.md"] == "unchanged"
    plain = Library(index, "fake", "plain")
    plain.ingest(folder)
    assert not any(text.startswith("[") for text in plain.store.get(include=["documents"])["documents"])
