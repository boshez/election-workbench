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
with "155 passed". If `uv` is not installed, run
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
export WORKBENCH_MODEL=google_genai:gemini-3.5-flash-lite GOOGLE_API_KEY=...   # or a local model
uv run python -m workbench.copilot "Who led the 2022 presidential race in Cebu province?"
uv run python -m workbench.copilot --verbose "How did Leni Robredo do across elections?"
```

The copilot is an agent (LangChain's `create_agent`, which runs on LangGraph). It decides
which tools to call, can call several, and retries when a tool refuses a request.
`--verbose` shows each call. Every run is logged to `data/logs/copilot_log.jsonl`.

| Tool | What it does |
| --- | --- |
| `list_contests`, `contest_results`, `winners_by_area`, `candidate_history`, `find_areas` | The Phase 1 query tools over the results database |
| `candidate_swing` | One candidate's share by area in two races (e.g. Robredo, 2016 VP to 2022 President), sorted by the size of the change |
| `scenario_swing` | "What if X points moved from Marcos to Robredo?": a uniform swing applied to every area of a single-seat race, showing which areas change hands, the new tally, and the swing each area would need to flip |
| `calculate` | Differences, sums, percent changes, shares and ratios, on numbers that already came back from a tool |
| `list_signals`, `attention` | Daily Wikipedia pageviews by day, week or month, with the peak and any elections or outages in the range |
| `search_documents` | The document library |

### How it works

| Choice | Why |
| --- | --- |
| Every tool result gets a key (T1, T2 for results, calculations and signals; D1, D2 for document excerpts) | The answer must cite keys, so each fact points to the exact call or passage it came from. |
| Citations checked in code after the answer | A key no tool returned is flagged, and an answer with no valid key is marked "unsupported". |
| Numbers checked in code after the answer | Every number of 100 or more, and every decimal, must appear in a tool result, the question or a tool's arguments; others are listed as unverified. Plain years (2022) are not figures and are not checked. |
| Each number checked against the right name | A figure that came from Robredo's row but is written next to Marcos (or the wrong province) is flagged, in the same sentence. It catches the error the number check can't: a real number from the data, pinned on the wrong person. |
| One automatic repair round | If the checks find unknown keys, unverified numbers, numbers on the wrong name, misquotes, no citations at all, or NOT FOUND without searching the documents, the problems go back to the model once and the revised answer is checked again. The page says when an answer was revised. If the repair call fails, the first answer is kept. |
| Document search also runs the user's own question | The model's paraphrase can miss a heading the user's words match ("tested against" finds "Decide what you are testing against"); both result lists are merged. |
| Places read the way people write them | "Quezon Province" is QUEZON, "Cebu City" is CEBU, "Region IV-A", "NCR" and "Calabarzon" find their regions, and a note under the answer says how the name was read. Names stored with the word stay as they are (Mountain Province). "Quezon City" means the Quezon in NCR because it has far more votes than any town of that name; "San Jose City" still asks, since no San Jose is clearly the largest. |
| A province that shares its name with a town is checked | "Who led Quezon?" could mean the province (Robredo) or Quezon City (Marcos). When the readings have different leaders, code refuses the province total and the copilot asks which one; when they agree (Cebu, Iloilo) it answers, with a note naming the towns. Saying "province" in the question, or earlier in the conversation, skips the question. |
| Winners come with a tally | `winners_by_area` always notes how many areas each candidate led, and takes a `leader` filter, so a 40-row cut can't hide the count. |
| Arithmetic only through `calculate`, which refuses inputs no tool returned | The model never does sums in its head, and every computed number is still traceable to the data. |
| Quotes before document keys are checked | For a document citation the model quotes a few words from the passage; code checks they are really there (link addresses in the passage are ignored). This catches "right answer, wrong passage". |
| Tool commands in the answer are caught | Small models sometimes write "[calculate with values: ...]" into the text instead of running the tool. Code spots it, sends it back once, and warns if it stays. |
| Ambiguous place names come back as a question | "Cebu", "Quezon" or "San Jose" without a province is refused with the options, and the copilot asks which one (status "clarify") instead of guessing. |
| Memory within a conversation | Earlier results stay citable and the model sees the last 3 turns, so "and in 2016?" works. |
| Readable names | Tool rows carry `candidate_name` ("Bongbong Marcos") next to the stored form ("MARCOS, BONGBONG"). |
| Caveats on cited results are printed under the answer by code | Notes such as "overseas posts are left out" reach the reader even when the model drops them. |
| "Not found" said in words counts | An answer that opens with "The documents do not contain ..." and cites no data result is marked NOT FOUND, like one that says it outright. |
| Optional router (`--router` or `WORKBENCH_ROUTER=1`) | One cheap call sorts the question (results, documents, both, out of scope) and the agent gets only the tools it needs. Off by default: turn it on if the test set says it helps. |
| Optional fallback model (`--fallback-model` or `WORKBENCH_FALLBACK_MODEL`) | When the first model's quota runs out, the same question goes to the second. |
| Long results cut at 40 rows; a step limit of about 11 tool calls | Keeps cost down and stops loops. |

### Test set: how good is it?

`config/copilot_eval.csv` holds 26 questions with known answers, taken from the database
and the documents: results, swings, swing scenarios, calculations, attention, documents,
questions that should get NOT FOUND, and one that should get a "which one?" back.

```bash
uv run python -m workbench.eval_copilot                       # every question once
uv run python -m workbench.eval_copilot --runs 3 --pause 5    # three times, gently
uv run python -m workbench.eval_copilot --ids r_swing,d_first_test
```

Each answer is graded in code: status, tools called (`a|b` in the file means either will
do), expected numbers (`a|b` again: votes or share, say) and phrases, cited source, and the copilot's own checks. It prints a score by group and saves every answer
to `data/logs/eval_<time>.csv`, with every tool call and its arguments. Run it after any change, and to compare models: the full
set once is about 100 model calls, so on Gemini's free tier run it on its own day (or use
the local model). Add real questions from the team as they come in, so the fixes are tested on questions
they were not made for.

| Run | Model | Score | Notes |
| --- | --- | --- | --- |
| 8 Dec 2026 | ollama:qwen3.5:9b | 17/24 | Before the repair round, tally note and directive refusals |
| 8 Dec 2026 | ollama:qwen3.5:9b | 20/24 | With them; 5 answers revised, 4 then passed. Next: province-and-town notes, search with the user's own words |
| 8 Dec 2026 | ollama:qwen3.5:9b | 20/24 | Same code run again: same score, but 3 of the 4 failures were other questions, so single answers flip by chance. Only `r_quezon` failed all three runs; now checked in code |
| 8 Dec 2026 | ollama:qwen3.5:9b | 46/52 (88%) | 26 questions, twice. Only `r_quezon_prov` failed both runs, most likely because "Quezon Province" matched nothing and the area search suggested Mountain Province. Fixed with the place-name reading above; tool commands in answers now caught |

### Known limits

- Small numbers (under 100, no decimals) are not checked, so ranks and seat counts rely
  on the model copying them correctly.
- A document citation without a quote is only noted, not failed, and a quote proves the
  words are in the passage, not that the passage supports the whole sentence.
- The wrong-name check looks at the nearest name in the same sentence, so it can miss a
  number placed after a long list of names, and it checks only numbers the number check
  covers (100 or more, or decimals).
- The province-or-town question compares leaders only. A vote count for "Cebu" is the
  province's (with a note), since the leaders agree; and a small town far away that
  shares a province's name, with a different leader, still triggers the question.
- `scenario_swing` moves the same share of the vote in every area. Real swings are
  uneven, so treat it as "how close was it", not as a forecast.
- No turnout: the results file has votes cast but no registered voters. A COMELEC voter
  count by city or province would add turnout and "what if turnout rose here" scenarios.
- Memory keeps 3 turns; start a new conversation when changing subject.
- Each question makes several model calls, so it costs more than a single `ask`.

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

The same workbench in a browser, with four tabs: **Ask** (the copilot, with follow-up
questions and live steps), **Search documents** (no AI), **Results** (look up any race to
check a number) and **Attention** (a chart of any Wikipedia signal). Each answer has
thumbs up and down. Every question, answer and rating is kept: in `data/logs/` on the Mac,
or in a free online database when `WORKBENCH_LOG_DB` is set (see below), so the hosted
page keeps them through restarts. The sidebar says where they go and has buttons to
download them. **New conversation** clears the memory.

### On the Mac

```bash
export WORKBENCH_PASSWORD='a long passphrase'
export WORKBENCH_MODEL=ollama:qwen3.5:9b
uv run streamlit run workbench/web.py --server.address localhost
```

Open http://localhost:8501 and type the password. The page stays locked until the
password is at least 12 characters, and every visitor must type it. `Ctrl-C` stops it.

### Online (Streamlit Community Cloud)

The hosted page runs from the public GitHub repo `boshez/election-workbench`, which holds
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
WORKBENCH_FALLBACK_MODEL = "google_genai:gemini-3.1-flash-lite"
```

The fallback line is optional: when the first model's daily quota runs out, questions go to
the second, which has its own quota.

4. Deploy. The first start installs the packages, downloads the embedding model and
   indexes the documents, so it takes a few minutes. Then open the app and log in.
5. Share it: send your boss the app's link and the password. The password is what keeps
   the page closed; the code and data in the repo are public anyway.

6. Keep the logs (optional, recommended). A hosted app loses its files when it restarts,
   so give it a free database for the questions, answers and ratings:
   - Sign up at https://console.neon.tech (free plan, no card), create a project, and copy
     its connection string (it starts with `postgresql://` and ends with `?sslmode=require`).
   - Add one line to the app's Secrets and save:

```toml
WORKBENCH_LOG_DB = "postgresql://...the Neon connection string..."
```

   The sidebar then shows "Logs: database at ...". If the database can't be reached, a
   record is kept on the host instead and the answer still appears. The thumbs-down
   answers are the best source of new test questions: download the feedback now and then
   and add the real questions to `config/copilot_eval.csv`.

To update the page, push to the repo; the app restarts with the new code. Secrets can be
changed later in the app's settings. If an answer fails, the page says why in plain words
(quota used up, key refused, model not found), and the full error is under **Manage app**
in the app's lower right.

| Point | Detail |
| --- | --- |
| Free quota | Flash-Lite allows about 500 requests a day; Gemini 3.8 Flash only 20. The daily count resets at midnight Pacific time (1pm in Karachi). |
| Better answers | `google_genai:gemini-3.8-flash` is the stronger model, but its free quota covers only a few questions a day. Linking a billing account in AI Studio lifts the limits; you then pay per use. |
| Logs | Without `WORKBENCH_LOG_DB`, questions asked online are logged on the host, which is wiped when the app restarts. Neon's free plan gives 1 GB per project, far more than years of questions. |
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

To make a pull available to the copilot and the web page, load it into the database
(this replaces the previous pull and leaves the results alone), then push the database:

```bash
uv run python -m workbench.build_db --pageviews data/raw/pageviews_<timestamp>.csv
```

- A `not_found` title is usually wrong or renamed. Copy the exact title from the
  Wikipedia address bar into `config/articles.csv`.
- `missing_after_first` in the gap report should be 0.
- The spike ratio is about 2 from noise alone, so compare attention articles with
  the escapism control articles, not with 1.
- English Wikipedia views are worldwide, days are UTC, and Wikipedia was blocked in
  Pakistan from 3 to 7 February 2023 (shaded red in the plots).
