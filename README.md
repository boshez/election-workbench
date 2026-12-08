# Election workbench

An in-house tool for the election modelling team. This repo holds:

1. **Phase 1, results database (Philippines):** past results in one DuckDB file, the
   Gate 1 checks against official totals, and the query tools the copilot will call.
2. **Phase 2, document library (RAG):** the team's documents, searched and
   answered with citations, or "NOT FOUND" when the documents do not say.
3. **Phase 2, copilot:** a LangGraph agent that answers a question by calling the
   query tools and the document library, with every number and claim cited.
4. **Signals, Wikipedia pageviews:** the first data feed for the cultural index
   (built early; it plugs in after v1).

Still to come in Phase 2: poll-PDF extraction with human approval, and a web page
for the team (Streamlit).

## Setup (once)

```bash
cd ~/election-workbench
uv sync
uv run pytest
```

`uv sync` installs Python 3.12 and the packages into `.venv`. `uv run pytest` should end
with "95 passed". If `uv` is not installed, run
`curl -LsSf https://astral.sh/uv/install.sh | sh` first and open a new Terminal tab.

## Phase 1: results database

### 1. Get a results file

The first adapter reads OpenHalalan's vote-count extract,
`NLE_Vote_Counts_2007-2025.csv.gz`: one row per candidate per locality per election.
It is in `data/output/` of https://github.com/RobertRLeung/openhalalan. If your copy's
columns differ, the loader stops and lists the columns it found.

**Data credit:** election results from OpenHalalan, under the Open Database License
(ODbL). `data/workbench.duckdb` is built from it and falls under the same licence, so
keep this credit with it.

If the firm already has cleaned Philippine results in another format, write a new
adapter instead (one function that returns the standard table; see
`workbench/sources/openhalalan.py`).

Put the file in `data/raw/`.

### 2. Build the database and run Gate 1

```bash
uv run python -m workbench.build_db --file data/raw/NLE_Vote_Counts_2007-2025.csv.gz
```

This loads the file into `data/workbench.duckdb`, runs the checks, and prints:

- **Checks.** Anything marked `error` must be 0. Warnings are worth reading: zero-vote
  races (the postponed 2025 BARMM election shows up here), positions missing from
  `config/position_scope.csv`, and years where a position has unusually few localities.
- **Official totals.** National sums compared with `config/official_totals.csv`
  (2019 Senate winners and the 2022 president and vice president, each with its source).
  - `match`: within the tolerance (1% by default, `--tolerance` to change it).
  - `mismatch`: loaded, but off. Find out why before changing anything.
  - `unmatched`: the source spells the name differently. The `suggestions` column
    shows close names; put the source's spelling in `last_name` and re-run with
    `--check-only`. Isko Moreno is listed as DOMAGOSO, which may need this.
- **Gate 1.** Passes when no error check fails and two election years match their
  official totals.

Re-run only the checks with `uv run python -m workbench.build_db --check-only`.
Write down any tolerance change and the reason for it.

### 3. Ask questions with the query tools

```bash
uv run python -m workbench.query list-contests --year 2022
uv run python -m workbench.query contest-results --year 2022 --position PRESIDENT
uv run python -m workbench.query contest-results --year 2022 --position PRESIDENT --level province --top-n 2
uv run python -m workbench.query winners-by-area --year 2022 --position GOVERNOR --level province
uv run python -m workbench.query candidate-history --last-name ROBREDO
uv run python -m workbench.query find-areas --query cebu
```

Add `--json` to see exactly what the copilot will receive.

### How it works

| Choice | Why |
| --- | --- |
| One standard table, one adapter per source | New sources only need a converter; checks and tools never change. |
| `source_id` and a SHA-256 of the file on every load | Every number can be traced to the exact file it came from. Reloading replaces that source in one transaction. |
| Tools refuse when two sources are loaded and none is chosen | The same votes are never counted twice. |
| `position_scope.csv` (national, region, province, district, city) | A governor race is decided per province, so its votes cannot be added up nationally. The tools refuse that instead of returning a meaningless total. |
| Locality is always (province, city) | City names repeat across provinces (San Jose is in Antique and Batangas). |
| Overseas posts in national totals, out of area breakdowns | National totals match the official canvass; provinces are not polluted by "AMERICAS". |
| Senate shares are shares of votes, not of voters | Voters pick up to 12 senators, so the tools say so in a note. |
| Fixed SQL with bound parameters | No SQL text ever comes from a user or a model, which is the safety rule for Phase 2. |
| Every tool returns notes and provenance | The copilot can say where each number came from and how to read it. |

### Known limits

- Official totals cover only the 2019 Senate winners and the 2022 president and vice
  president. Add more rows, with sources, as you find them.
- Area names change over time (Maguindanao split into del Norte and del Sur in 2022),
  and there is no area crosswalk yet. Comparing a province across years needs one.
- This file has no registered voters or ballots cast, so there is no turnout tool yet.
- The analysis this layout came from reported low 2013 Senate coverage in the file. The
  coverage check will show it if your copy has the same gap.

## Phase 2, part 1: document library (RAG)

### 1. Add documents

Put PDF, Markdown or text files in `data/library/`: electoral rules, COMELEC
resolutions, pollster methodology notes, the firm's past write-ups. Scanned PDFs
have no text layer and need OCR first; the ingest step tells you which ones.

### 2. Index them

```bash
uv run python -m workbench.library_cli ingest
```

The first run downloads the local embedding model (about 70 MB). Ingest writes
`data/library/catalog.csv` with a row per file. Fill in `country` (PH, PK, US; a
document that covers several countries lists them all, like `PH;PK`),
`year`, `doc_type` (law, methodology, write-up...) and `source_url`, then:

```bash
uv run python -m workbench.library_cli refresh
```

Run `ingest` again whenever files change. Unchanged files are skipped, changed
files are replaced, and deleted files are dropped from the index.

### 3. Search (free) and ask (uses the API)

```bash
uv run python -m workbench.library_cli search "canvass timeline" --country PH
export ANTHROPIC_API_KEY=sk-ant-...
uv run python -m workbench.library_cli ask "What is the canvass timeline?" --country PH
```

Set the key once per Terminal session, and never put it in the repo. `search` shows the passages the AI would see, at no cost. `ask` sends only those
passages to the model, which must answer from them with numbered citations or
reply NOT FOUND. Filters: `--country`, `--doc-type`, `--year-from`, `--year-to`.
For a cheaper model: `export WORKBENCH_MODEL=anthropic:claude-haiku-5-5`. With no API
key, use a local model instead (see "Running without an API key" below).
Every question and answer is logged to `data/logs/ask_log.jsonl`.

### 4. Measure it

`config/golden_questions.csv` holds test questions: the question, the file that
answers it, an `expected_phrase` the right passage must contain, and `should_find`
(yes or no; include a few the library should *not* answer). Twelve starter questions
cover the first three documents; replace them with the team's real questions as the
library grows, aiming for 30 as in the plan. Then:

```bash
uv run python -m workbench.library_cli eval
uv run python -m workbench.library_cli eval --with-answers
```

The first grades search only and is free. The second also grades the answers and uses the API.

### How it works

| Choice | Why |
| --- | --- |
| Hybrid search: vectors plus BM25 keywords, merged by reciprocal rank fusion | Vectors find the same meaning in different words; keywords find exact terms like "Resolution No. 10727" that vectors blur. |
| Local embeddings (fastembed, BAAI/bge-small-en-v1.5) | Free, and documents never leave the machine to be indexed. |
| Own fastembed wrapper, PDFs read with pypdf | `langchain-community` is being sunset, so the project does not depend on it. |
| Markdown split at its headings; each chunk starts with its section path | A heading stays with the text it introduces, so "Step 1: Decide what you are testing against" helps find the answer below it. `--chunker plain` gives the old fixed-size split for comparison. |
| Stable chunk ids from the file's SHA-256, page and offset | Re-ingesting is safe, and only changed files are re-embedded. |
| The index records which embedding model built it | Mixing models would silently break search, so it refuses instead. |
| Citations checked in code after the model answers | Citations to excerpts that do not exist are flagged, answers with none are marked "unsupported", and uncited sentences are counted. |
| No matching documents means no model call | Nothing to cite means nothing to say, and no cost. |
| The model may not calculate new numbers | Numbers come from the query tools in Phase 1, never from the model's arithmetic. |
| Model set by `WORKBENCH_MODEL` through LangChain's `init_chat_model` | Swap provider or model without code changes. |

### Known limits

- The embedding model is English. Tagalog or Urdu documents need a multilingual
  model; changing it means deleting `data/index/` and ingesting again.
- DOCX is not read yet; save Word files as PDF.
- There is no relevance cut-off yet. Use the golden questions to see where search
  fails before adding one.
- First real use is on your machine: the embedding download and the API call could
  not be tested from where this was built.

## Phase 2: the copilot

```bash
export ANTHROPIC_API_KEY=sk-ant-...
uv run python -m workbench.copilot "Who led the 2022 presidential race in Cebu?"
uv run python -m workbench.copilot --verbose "How did Leni Robredo do across elections?"
```

The copilot is an agent (LangChain's `create_agent`, which runs on LangGraph) with six
tools: the five query tools from Phase 1 and `search_documents` from the library. It
decides which to call, can call several, and retries when a tool refuses a request.
`--verbose` shows each call. It uses whatever is built: the results database, the
document index, or both. Every run is logged to `data/logs/copilot_log.jsonl`.

### How it works

| Choice | Why |
| --- | --- |
| Every tool result gets a key (T1, T2 for results; D1, D2 for document excerpts) | The answer must cite keys, so each fact points to the exact call or passage it came from. |
| Citations checked in code after the answer | A key no tool returned is flagged, and an answer with no valid key is marked "unsupported". |
| Numbers checked in code after the answer | Every number of 100 or more, and every decimal, must appear in a tool result, the question or a tool's arguments; others are listed as unverified. This enforces "numbers come only from tools". |
| The model may not calculate | It quotes the tools' figures and says when a calculation is not done here. A calculation tool can be added later, so arithmetic is also done by code. |
| Refused tool calls get no key | A wrong request (a governor race added up nationally, say) returns the tool's explanation, which the agent uses to retry. |
| Long results are cut at 40 rows, with an instruction to narrow the query | Keeps cost down, and stops the model describing rows it never saw. |
| Step limit (about 11 tool calls) | A confused run ends with NOT FOUND instead of looping and spending tokens. |
| The caveats on cited results are printed under the answer by code | Notes such as "CEBU is also a province" or "overseas posts are left out" reach the reader even when the model drops them. |
| Tool descriptions are the query tools' own docstrings | One source of truth for people and for the model. |

### Known limits

- Tested offline with a scripted stand-in model. The first real run is on your machine.
- Small numbers (under 100, no decimals) are not checked, so ranks and seat counts
  rely on the model copying them correctly.
- Each question makes several model calls, so it costs more than a single `ask`.
- The checks confirm that a cited key exists and that numbers match a tool result, not
  that the passage supports the sentence. `--verbose` lists passages that were
  returned but not cited, which shows when a better passage was passed over.
- 34 names in the 2022 data are both a province and a city or town (Cebu, Quezon,
  Batangas...). A city-only query on one of them carries a note saying so, and the code
  prints it under the answer even when the model leaves it out.

## Running without an API key: a local model

`ask`, `eval --with-answers` and the copilot can use a free model that runs on the
Mac through Ollama instead of Claude. The embeddings were already local, so with this
nothing leaves the machine at all.

1. Install Ollama from https://ollama.com/download and open it.
2. Download the model once (about 7 GB):

```bash
ollama pull qwen3.5:9b
```

3. Point the workbench at it, once per Terminal session:

```bash
export WORKBENCH_MODEL=ollama:qwen3.5:9b
uv run python -m workbench.copilot --verbose "Who led the 2022 presidential race in Cebu?"
```

If Ollama is closed or the model is not downloaded, the command says which and stops.

| Setting | Why |
| --- | --- |
| Context window set to 16k tokens in code (`WORKBENCH_NUM_CTX` changes it) | Ollama's own default is 4k on most laptops, and it cuts longer prompts from the start, where the rules and tool list sit, without saying so. |
| Thinking off unless `WORKBENCH_THINK=1` | Faster. Turned on, it can help with multi-step questions, and its notes are kept out of the answer. |
| Answer length capped in `num_predict` | Ollama ignores the `max_tokens` setting Claude uses. |

What to expect: slower answers, and a weaker model than Claude at multi-step tool use.
More NOT FOUND, "unsupported" and unverified-number warnings are the checks doing their
job. Keep the questions and compare with Claude once there is a key. If the Mac runs
short of memory, use `qwen3.5:4b` in both commands above.

## The web page

The same workbench in a browser, with three tabs: **Ask** (the copilot), **Search
documents** (no AI, free) and **Results** (look up any race to check a number).

### On the Mac

```bash
export WORKBENCH_PASSWORD='a long passphrase'
export WORKBENCH_MODEL=ollama:qwen3.5:9b
uv run streamlit run workbench/web.py --server.address localhost
```

Open http://localhost:8501 and type the password. The page stays locked until the
password is at least 12 characters, and every visitor must type it. `Ctrl-C` stops it.

### Online (Streamlit Community Cloud)

The hosted page runs from the private GitHub repo `boshez/election-workbench`, which holds
the code, `data/workbench.duckdb` and the files in `data/library/`. The search index is
rebuilt on the host's first start. The AI model is Google's Gemini 3.5 Flash-Lite on the
free tier (about 500 requests a day; each question uses several).

1. Get a free Gemini API key at https://aistudio.google.com/apikey (no card needed).
2. At https://share.streamlit.io, signed in with GitHub, click **Create app**, then
   **Yup, I have an app**. Repository `boshez/election-workbench`, branch `main`, file
   path `workbench/web.py`.
3. Click **Advanced settings**, choose Python **3.12**, paste this into **Secrets** with
   your own values, and click **Save**:

```toml
WORKBENCH_PASSWORD = "the passphrase your boss will type"
WORKBENCH_MODEL = "google_genai:gemini-3.5-flash-lite"
GOOGLE_API_KEY = "your Gemini key"
```

4. Deploy. The first start installs the packages, downloads the embedding model and
   indexes the documents, so it takes a few minutes. Then open the app and log in.
5. Share it: an app from a private repo is private. On the app, click **Share** and invite
   your boss's email (he signs in with Google or an emailed link), or click
   **Make this app public** so the link plus the password is enough.

To update the page, push to the repo; the app restarts with the new code. Secrets can be
changed later in the app's settings. If an answer fails, the page says why in plain words
(quota used up, key refused, model not found), and the full error is under **Manage app**
in the app's lower right.

| Point | Detail |
| --- | --- |
| Free quota | Flash-Lite allows about 500 requests a day; Gemini 3.8 Flash only 20. The daily count resets at midnight Pacific time (1pm in Karachi). |
| Better answers | `google_genai:gemini-3.8-flash` is the stronger model, but its free quota covers only a few questions a day. Linking a billing account in AI Studio lifts the limits; you then pay per use. |
| Logs | Questions asked online are logged on the host, which is wiped when the app restarts. |
| Results data | To refresh it, rebuild `data/workbench.duckdb` on the Mac and push it. |

### Settings

`.streamlit/config.toml` is read both on the Mac and on the host: no usage statistics sent
to Streamlit, no developer menu or error details for visitors, and the experimental agent
API kept off. Settings come from environment variables (`WORKBENCH_PASSWORD`,
`WORKBENCH_MODEL`, `GOOGLE_API_KEY`, ...) or, on the host, from the Secrets box, whose
values are copied into the environment when the page starts.

## Signals: Wikipedia pageviews

```bash
uv run python -m workbench.fetch_pageviews --contact you@example.com
uv run python -m workbench.check_pageviews
```

The fetch pulls daily views for the articles in `config/articles.csv` into a new,
time-stamped file in `data/raw/`. The check writes a gap report, an election spike
check and one plot per article to `outputs/`.

- A `not_found` title is usually wrong or renamed. Copy the exact title from the
  Wikipedia address bar into `config/articles.csv`.
- `missing_after_first` in the gap report should be 0.
- The spike ratio is about 2 from noise alone, so compare attention articles with
  the escapism control articles, not with 1.
- English Wikipedia views are worldwide, days are UTC, and Wikipedia was blocked in
  Pakistan from 3 to 7 February 2023 (shaded red in the plots).
