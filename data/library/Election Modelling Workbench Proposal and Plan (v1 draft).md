# Election Modelling Workbench: Proposal and Plan (v1 draft)

Dec 2, 2026 · @Shoaib Taimur

## Summary

We propose an in-house workbench that holds clean election data, scores every model against past results, and lets the team ask questions in plain English and get sourced answers. A first version covering the Philippines takes about 3 weeks to build and should cost roughly $10–25 a month to run on a lean setup.

The aim is speed and trust: new models get tested on history quickly, every number traces back to a source, and less time goes on cleaning data. This is a v1 draft, to be sharpened with your input (see the last section).

## What it does

Five parts, each removing one slow step from election modelling.

| Part | What it does | Why it helps |
| --- | --- | --- |
| Clean results database | Historical results, turnout and geography per country, with boundary changes handled and every number tied to a source and date | Stops the team re-cleaning the same data for each new model |
| Backtest harness | Runs any model on past elections and scores it (accuracy, Brier score, calibration) | One yardstick for every model |
| Scenario simulator | Simulates thousands of outcomes from polls and swing, turnout and regional-correlation assumptions | Shows a range, not a single confident number |
| Signals library | Attention and mood series (Wikipedia, news volume, Google Trends) lined up by date, tested as model inputs with safeguards against false leads | Tests cultural signals honestly before anyone relies on them |
| Copilot | Answers plain-English questions by calling the parts above and citing sources | Faster answers for the whole team |

## Where RAG and LangChain fit

RAG finds the right source before the AI answers; LangChain connects the AI to our data and models.

- **RAG (retrieval-augmented generation)** is the AI's librarian. It searches our library of electoral rules, pollster methodology notes, papers and past model write-ups, then answers with a citation. It also reads pollster PDFs (Pulse Asia, SWS), which have no data feed, and pulls the poll numbers into a table that a person approves before use.
- **LangChain** is the wiring. It lets the AI call fixed tools: look up results, run a backtest, run a simulation, fetch a signal. The numbers come from our database and code, never from the AI's memory.

Three rules keep it trustworthy: numbers come only from tools, written claims come only from cited sources, and the tool says "not found" when it has neither.

## Tech stack

Everything is free, open-source software except the AI model, which is a paid service.

| Layer | Choice | Plain-words role |
| --- | --- | --- |
| Language | Python 3.12 | The programming language for everything |
| Data | DuckDB and Parquet files | A fast database held in a single file, with no server to run |
| Modelling | numpy, scipy, statsmodels, scikit-learn | Statistics, backtests and simulations |
| AI wiring | LangChain with LangGraph | Connects the AI to our data and tools |
| AI model | Claude through its paid API | Reads questions and poll PDFs and calls our tools |
| Document search (RAG) | Chroma with local embeddings | Stores and finds our rules, methods and reports |
| Interface | Streamlit | The web page the team uses |
| Testing | pytest and the 30-question test set | Checks that nothing breaks after a change |
| Hosting | Small rented server with Docker and a password | Keeps it running for the team |

The AI model sits behind a single setting, so switching providers later does not mean rewriting the system.

## Build plan

The first version takes about 3 weeks, in three phases that each end with a pass-or-fail check.

&#91;embedded content: build plan · 3 phases, 3 gates\]

Each gate must pass before the next phase starts. If one fails, we fix it before adding anything new.

## Budget

Running costs are small: about $10–25 a month lean, or $30–70 a month with a stronger AI model and backups. The larger cost is build time.

| Monthly item | Lean (USD) | Comfortable (USD) | Notes |
| --- | --- | --- | --- |
| Server hosting | 5–6 | 6–12 | Small rented server, always on |
| AI model usage | 5–15 | 20–50 | Scales with questions asked and poll PDFs read |
| Storage and backups | 0 | 0–5 |  |
| Data sources | 0 | 0 | All planned sources are free |
| **Monthly total** | **about 10–25** | **about 30–70** | Add 20% contingency |

**Build time:** about 3 weeks for version 1 (Philippines). Build cost = weeks × day rate, to be filled in.

**Assumptions.** Lean assumes about 500 questions a month and a small AI model; comfortable assumes about 2,200 questions a month and a mid-tier model. Figures are approximate, taken from search summaries of provider price lists rather than the providers' own pages, so confirm before committing: [Claude API prices, April 2026 summary](https://dev.to/claudeguide/claude-api-pricing-2026-complete-breakdown-with-calculators-26c8) and [Hetzner server prices, 2026 review](https://allin2026888.github.io/vps-reviews/hetzner-review.html). Some Google Gemini prices are scheduled to change on 1 January 2027, so we will set a monthly spend cap with whichever provider we choose.

## Risks and open decisions

The biggest risks are data access and data rights, not software.

| Risk | Why it matters | Fallback |
| --- | --- | --- |
| Data licences | Reuse terms for Philippine results datasets and pollster reports are not yet checked | Use official sources and enter poll numbers by hand |
| Philippine results are hard to machine-read | COMELEC's online results are listed as not machine readable by IDEA, so cleaning may take longer than a week | Start with two past elections and confirm the totals match |
| Some listed data sources unverified | A few repositories named in the research brief could not be confirmed | Confirm two cycles download cleanly before building on them |
| Data sensitivity | Polls and client work should not go through free AI tiers, which may use inputs to improve products | Paid tier with no training on inputs, or a local model |
| Signals may not predict | Attention data does not show direction, and there are few elections to test on | Treat signals as experimental and report weak results honestly |
| Cost drift | AI and hosting prices change | Monthly spend cap and per-user usage logs |

## How it will be built and checked

AI coding assistance (Claude Code) will help with drafting and explaining code, and everything is run and tested by me before it is trusted.

- **Numbers from tools only.** Results come from the database and tested code, never from the AI's memory.
- **Test set.** About 30 questions with known answers, re-run after every change.
- **Backtests.** Every model is scored on past elections with the same yardstick, and the scores stay visible.
- **Human review.** Poll numbers read from PDFs are approved by a person before they enter the database.
- **Usage logs.** Who asked what, and what it cost.

## Questions to shape version 2

Six answers would let us tighten scope, cost and timing.

- [ ] Which countries and elections come first? Version 1 assumes the Philippines, then the US.
- [ ] What slows the team down most today: data cleaning, comparing models, client-ready outputs, or something else?
- [ ] Who will use it, and how many people?
- [ ] Can poll PDFs and model outputs go to an external AI provider, or must they stay on our own machines?
- [ ] Is there a monthly budget ceiling, and a preferred AI provider or hosting setup?
- [ ] What would count as success after the first 3 weeks?
