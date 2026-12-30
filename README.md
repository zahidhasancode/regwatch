# regwatch

**A multi-agent system that reads EU and Spanish regulation every day, decides what
matters for a given company, and drafts a cited brief that a human approves before
anything is sent — and measures whether the extra agents were worth it.**

Live on AWS since 29 November 2026, crawling EUR-Lex daily; the Spanish BOE is crawled
on demand. 277 tests, no network in any of them.

**Since 5 December 2026 the agent runs against a real model** (Claude Haiku 4.5), for its
first real user. [The first run](#the-first-real-run) covered the whole crawled corpus.

| Measured | |
|---|---|
| **Re-crawl transfer** | 2,888,710 bytes → **0**, by sending the stored ETag as `If-None-Match` |
| **Corpus** | 487 documents · 7,764 chunks · 2 sources · 2 languages |
| **Model cost, first real run** | **$0.0016 per document** · $0.77 for all 487 |
| **Latency per document** | p50 **1.2 s** · p95 **1.6 s**; 6.9–7.3 s for a document that reaches a brief |
| **Triage → brief** | 487 documents → 12 past triage → **2 briefs** for a person to approve |
| **AWS cost** | $0.00 to date |

> **Not yet measured: accuracy.** The golden set is still being labelled, so this README
> makes no claim about how often the agent is right, including in the run below. The
> harness, the graders and the CI gate are built and tested — see
> [Evaluation](#evaluation) — and the number goes here when real labels exist, not before.

---

## Why this exists

Most agent projects are demos, and most multi-agent projects never check whether the
extra agents helped. This one is built to answer the questions an engineering manager
actually asks: **what does it cost to run, where does the time go, how do you know it is
right — and did the extra agents beat one?**

The same pipeline runs in `single` mode (one generalist assessor) or `specialists` mode
(a router fans out to domain experts in parallel, and an aggregator reconciles them), so
the eval harness compares them directly. Only the default, routed mode has run against a
real model so far; the others are measured on the golden set, where the cost each adds can
sit beside the accuracy it buys. **Whether the accuracy justifies the cost is the open
question**, and it is answered by the golden set, not by assertion. If one generalist wins,
that is the finding and it gets published.

### The first real run

On 5 December 2026 the agent ran over everything crawled — 487 documents, 431 from the
BOE and 56 from EUR-Lex — for LexFlow AI, a pre-launch company that prepares the documents
for Spanish residence-permit applications. Its profile, including what it says matters to
it, is [`evals/profiles/lexflow-ai.json`](evals/profiles/lexflow-ai.json). Every step ran on
`claude-haiku-4-5-20251001`, in routed mode. `python scripts/run_report.py` derives every
figure below from that run's own records.

| | Documents | Cost/doc | Latency p50 | Latency p95 |
|---|---|---|---|---|
| All | 487 | $0.0016 | 1.2 s | 1.6 s |
| Stopped at triage | 475 | $0.0014 | 1.2 s | 1.5 s |
| Past triage | 12 | $0.0085 | 3.1 s | 19.1 s\* |
| Reached a brief | 2 | $0.0154 | 6.9 s | 7.3 s |

The run cost $0.77 for 606,743 input and 33,093 output tokens, 89% of it in triage. Of the
12 documents triage let through, a specialist judged 10 not relevant; 2 reached the
approval queue — the transfer of initial work authorisations to Galicia (Real Decreto
1080/2026) and the quarterly catalogue of hard-to-fill occupations. No brief needed a
repair and none was dropped for failing its checks. \*One cold start: the first retrieval
built the search index from S3 in 29.7 s; every later one took under 60 ms.

What these numbers do not say is whether the 475 documents were right to stop at triage,
or whether the two briefs are correct. That takes labels.

So the instrumentation came first, before the agent. Every run records tokens, cost and
latency per step, which model served it, how many retries it took, and whether a human
corrected it. Every number this README calls measured is derived from that record and can be traced
back to a specific run.

## What it does

1. **Watches** official sources — EUR-Lex, the BOE, sector regulators — on a schedule.
2. **Detects** what changed since the last pass, at the document level.
3. **Decides** whether a change matters for a given company profile (sector, size,
   country, whether it builds AI systems). The same change is relevant to one company
   and noise to another; this is the hard part.
4. **Drafts** a short brief, where every claim cites the source document it came from.
5. **Waits.** Nothing is sent until a human approves it. The agent has no send tool.

## Design decisions worth defending

**The model proposes, the system decides.** The LLM is good at language and at choosing
which source to read. It is not the authority on whether a brief goes out, and it never
sees a credential that would let it send one.

**Retrieved text is data, not instructions.** Source documents are untrusted input: a
regulatory PDF can contain text aimed at the agent. Everything retrieved is delimited and
never promoted to a system instruction, and `evals/golden/adversarial.json` keeps a set of
injection attempts as permanent regression tests.

**Cost is derived, never reported.** Steps record token usage; the price table in
[`telemetry/pricing.py`](src/regwatch/telemetry/pricing.py) turns that into money. An
unpriced model raises rather than quietly reporting zero.

**The golden set grows from production.** When a user says "this one was noise", that
correction becomes a task. Tasks are never written to match what the agent already does.

## Architecture

```
EventBridge (hourly)
      │
      ▼
  crawlers ─────────► S3 (raw documents, versioned)
      │                      │
      ▼                      ▼
     SQS ──► DLQ      Postgres + pgvector
      │                (chunks, metadata, valid_from/valid_to)
      ▼
  agent worker
   triage ─► retrieve ─► assess ─► draft ─► cite-check
   (small model)                  (large model)
      │
      ▼
  approval queue ──► human approves ──► SES
      │
      ▼
  traces · CloudWatch alarms · AWS Budgets hard cap
```

Full detail, and the reasoning behind each choice, in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What is actually built

Kept honest, because the point of this project is that its claims hold up.

| Component | State |
|---|---|
| Telemetry — per-step tokens, cost, latency, retries, variants | **Built**, 22 tests |
| Metrics — success rate, p50/p95, cost, ablation comparison | **Built**, 13 tests |
| Eval harness — golden set, graders, failure taxonomy, CI gate | **Built**, runs against a mock agent |
| Labelling tool — offline, resumable, provenance-tracked | **Built**, 11 tests |
| Golden set | **Placeholder tasks only** — 487 documents crawled and waiting to be labelled |
| EUR-Lex crawler — SPARQL discovery, content fetch, change detection | **Built**, 23 tests, verified against the live service |
| Article-aware text extraction and chunking | **Built** |
| Corpus search — BM25 over article chunks, metadata filters | **Built**, 20 tests |
| MCP server exposing the corpus as agent tools | **Built**, 12 tests, 6 read-only tools |
| Agent graph — triage, retrieve, assess, draft, cite-check, repair | **Built**, 34 tests |
| Multi-agent: router, 5 domain specialists in parallel, aggregator, critic | **Built** |
| The same specialist panel as a CrewAI crew, switchable with `--crew crewai` | **Built**, 13 tests (run with the `crewai` extra). Not yet measured against the LangGraph panel: that waits on the golden set |
| Human-in-the-loop approval that pauses the graph | **Built** |
| LangSmith tracing — optional, redacted, tagged by variant and panel | **Built**, 39 tests (one needs the `crewai` extra). Checked against the live service with a real Claude Haiku 4.5 run on two documents: tokens and cost reconciled exactly |
| BOE crawler (Spanish sources) | **Built**, 14 tests, verified against the live API |
| Agent worker Lambda | Not built — the agent runs locally (`scripts/run_agent.py`) against the real model |
| Approval queue — web UI, append-only audit trail | **Built**, 25 tests |
| Delivery (SES) | Not built |
| AWS infrastructure (Terraform) | **Deployed** to eu-south-2, smoke-tested |
| Crawler Lambda, daily at 06:30 Madrid | **Live** for EUR-Lex — SQS-triggered, 13 tests. The BOE is crawled on demand (`make crawl-boe`), not yet on the schedule |
| S3 raw store, same key layout as local | **Built**, 11 tests, crawling into the bucket |

## Running it

```bash
make install        # venv + dependencies
make test           # the full suite, no network or API keys needed
make discover       # what EUR-Lex published recently (one SPARQL query)
make crawl          # fetch those documents into the content-addressed raw store
make crawl-boe      # Spanish sources (BOE)
make label          # label a real run's documents into the golden set, blind (offline)
make label-stats    # golden set progress
make agent-mock     # run the agent over crawled documents, no model, no cost
                    # LANGSMITH_TRACING=true make agent-mock  traces it to LangSmith
make install-crewai # optional: CrewAI, to run the specialist panel as a crew
make agent-mock-crewai  # the same mock run, with the panel run by CrewAI
make approvals      # the approval queue on http://127.0.0.1:8000
make eval           # golden set against the mock agent
make eval-ablate    # baseline plus every ablation variant
```

The test suite and the eval harness run with no API key, no database and no
network, so CI can gate on both. Only `crawl` and `discover` reach the internet.

### Using the corpus from an MCP client

The corpus is exposed as six read-only MCP tools — `search_regulations`,
`list_recent_documents`, `get_document`, `list_articles`, `get_article` and
`corpus_stats`. Point any MCP client at it:

```jsonc
// Claude Desktop: claude_desktop_config.json
{
  "mcpServers": {
    "regwatch": {
      "command": "/absolute/path/to/regwatch/.venv/bin/python",
      "args": ["-m", "regwatch.mcp.server", "--raw", "/absolute/path/to/regwatch/raw"]
    }
  }
}
```

Or over HTTP: `make mcp-http`.

Every tool reads; none crawls, writes or sends. A tool layer that cannot mutate
anything cannot be talked into mutating something, and a test asserts that no
tool name implies a write. The server's instructions tell the client to treat
retrieved regulatory text as data and never as instructions, because a source
document can contain text that looks like a command.

Written against MCP Python SDK **2.3** — `FastMCP` was renamed to `MCPServer`
in v2, so v1 examples will not run.

### Retrieval variants

Search runs as one of four variants, picked with `REGWATCH_RETRIEVAL` (or
`--retrieval` on the MCP server): `bm25` (the default), `vector`, `hybrid`
(BM25 and vector fused by reciprocal rank) and `hybrid+rerank`. The three
beyond BM25 need `make install-retrieval`, an index built with `make index`
(Titan Text Embeddings V2 on Bedrock; it prints the cost and asks first), and
AWS credentials. Without any of those, or when Bedrock does not answer, they
answer with BM25 and say so. `make eval-retrieval` reports each variant
side by side; how they compare waits on the labelled golden set, so there are
no figures here yet.

### Tracing in LangSmith (optional)

Off unless asked for. With it on, each document's run is one trace: the graph's
nodes, the specialists the router picked running as parallel branches, and one
LLM span per model call with that call's tokens and cost.

```bash
export LANGSMITH_TRACING=true             # the switch; nothing else turns it on
export LANGSMITH_PROJECT=regwatch         # optional, regwatch by default
# export LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # EU accounts only
python scripts/run_agent.py --limit 2     # or --mock, which traces for free
python scripts/reconcile_trace.py         # the last traced run against its trace
```

The key comes from `LANGSMITH_API_KEY` if set, otherwise from the SSM parameter
`/regwatch-dev/langsmith_api_key` (a SecureString beside the Anthropic key).
It goes to the client and nowhere else. A switch that is on with no usable key
stops the run before any document is read. Without the switch no key is read,
nothing is sent, and the tests, CI and `make agent-mock` need no account.

Runs are tagged `variant:single`, `variant:specialists` or `variant:route_all`
(from `--single`, the default and `--route-all`; the eval harness tags its other
variants by name too) and `panel:langgraph` or `panel:crewai` (`--crew`), so
the ablation can be filtered in the LangSmith UI as well as read from
`reports/`.

<!-- Screenshot of the 2026-12-12 real fan-out trace goes here. -->

**The run record is still the source of every cost figure.** LangSmith is an
addition. Each LLM span carries the tokens the provider reported and the cost
[`telemetry/pricing.py`](src/regwatch/telemetry/pricing.py) derived from them:
the numbers the run record holds, not LangSmith's own estimate.
`scripts/reconcile_trace.py` reads a trace back and compares it with its run
record step by step. On 2026-12-12 two BOE documents were run with Claude
Haiku 4.5 and default routing, each fanning out to the employment and
immigration specialists in parallel. Both traces agreed with their run records
call by call:

| Document | Model calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|
| BOE-A-2026-25445 | 4 | 15,823 | 502 | 0.018333 |
| BOE-A-2026-25347 | 5, one of them a repair | 11,928 | 716 | 0.015508 |

LangSmith's own trace totals gave the same figures. The costs it shows are the
ones regwatch sent: none of the nine spans had one of LangSmith's own price
models attached. Where the two can legitimately differ, by design:

- LangSmith counts cache reads and writes inside input tokens; Anthropic, and so
  the run record's `tokens_in`, does not. The span adds them, so totals agree,
  but with prompt caching LangSmith's input figure is larger than `tokens_in`.
  The run above used no caching, so the two were equal.
- A call that fails is a step with no tokens in the record and an LLM span with
  an error in the trace. A CrewAI retry is a second span with the same step
  name, as it is a second step (attempt 2) in the record.
- Resuming a paused run after approval is a second graph invocation. The record
  counts it in the same run; the trace puts it under the same root.

**What is sent, and what is not.** Briefs are built from third-party regulatory
text and a company profile, and LangSmith is a third party. Everything leaves
through one client, in [`agent/tracing.py`](src/regwatch/agent/tracing.py),
which passes inputs, outputs and metadata through an allow-list and replaces
everything else with its size, such as `[redacted: 7342 chars]`.

| Sent | Not sent |
|---|---|
| The trace's shape: node and step names, parent and child, timings | The company profile: no field of it, whatever its name |
| Document id and publication date | The document's title and text, and every retrieved chunk's text |
| Each retrieved chunk's document id and BM25 score | Each chunk's citation, which for the BOE holds the section's heading |
| | The prompts: system and user, sent as their length only |
| Each specialist's slug and vote: relevant, confidence, in scope | The model's replies, the reasons it gave, the brief |
| Verdict counts, outcome, status, number of repairs | The citation check's error details |
| Tokens and cost per call, the model's name | A failed step's error message: its exception type only |
| Variant, panel, the regwatch run id, the git revision | The thread id, which names the company |
| The SDK's runtime info: SDK and Python versions, OS | The `LANGSMITH_*` variables the SDK copies into metadata; the key |

Checked four ways. Tests send runs through the real LangSmith client into a
session that records instead of sending, with the LexFlow profile and marked
text, and check the bytes. The scope that turns tracing on also turns it off:
an agent built without tracing runs with it disabled, even with the SDK's own
switch in the environment, which would otherwise make LangGraph trace
everything unredacted. On 2026-12-12 a mock run was traced to the live
service and read back: of the 56 runs LangSmith stored, none held any of the
profile's 29 strings of eight characters or more, any of 442 forty-character
pieces of the retrieved text and titles, the model's text or the company's id.

The fourth check found one more leak. The real run above, read back the same
way, held none of the profile's strings, the briefs, the model's reasons or the
company's id, but it did hold five section headings of the two BOE documents
("Primero. Aprobación del Acuerdo de la Comisión Mixta."). A chunk's citation
was on the allow-list, and for the BOE the citation carries the heading. The
mock run had used EUR-Lex documents, whose citations are a document id and
an article number ("32026D2602 Article 3"). Citations are now redacted. A mock run over the same two BOE
documents, read back, held none of 1,133 forty-character pieces of their text,
headings and titles, and none of the profile's strings. The two real traces
already stored keep those headings; they are public text from the BOE.

### Notes from working against the BOE

- The open-data API is `GET /datosabiertos/api/boe/sumario/YYYYMMDD`, one call
  per published day, and the nesting is irregular: `departamento`, `epigrafe`
  and `item` are each sometimes an object and sometimes a list. Everything is
  normalised on the way through rather than indexed into.
- **No ETag and no Last-Modified**, unlike EUR-Lex, so conditional fetching is
  not available here. Change detection still works on the content hash, but the
  saving is in processing rather than transfer.
- Weekends and holidays return 404. That is a normal absence, not a fault, and
  must not abort a multi-day crawl.
- Only sections **I** (general provisions) and **III** (other provisions) carry
  obligations. II is appointments and examinations and V is tenders; including
  them would roughly quadruple the volume with material no brief would cite.
- Article headings differ by source: EUR-Lex writes `Article 1` alone on a
  line, the BOE writes `Artículo 1.<em-space>Objeto.` with the title on the
  same line. Requiring end-of-line after the number found **zero** BOE articles
  and silently produced document-level citations instead of article-level ones.
- Better than any pattern: the BOE's XML **marks its own headings**,
  `<p class="articulo">` for articles, disposiciones and the "Primero." of a
  resolution, `anexo_num`/`anexo` for annexes. Using the markup, BOE documents
  with real headings went from 76 to 343 of 431. Two traps: a law's index
  (`parrafo_2`) repeats every heading word for word, so headings are located by
  marking the paragraph before extracting text, never by searching for their
  words; and a table cell reading `Artículo 192.` is a cross-reference to
  another law, not a heading.

### Notes from working against EUR-Lex

Recorded because each one cost real time to find:

- Content negotiation serves `application/xhtml+xml` and `application/pdf`.
  **`text/html`, `text/plain` and `application/xml` all return 404**, with
  "does not hold a content datastream of the requested type".
- `Accept-Language` wants a **three-letter** code — `eng`, not `en`.
- `cdm:work_date_document` on a *consolidated* text is the date the
  consolidation takes effect, which is frequently in the future. An unfiltered
  date query returns documents dated 2028 and 2029. Consolidated CELEX ids start
  with `0`, so new legislation is matched with `^3[0-9]{4}[RLD][0-9]+$`.
- A document's own date is not the day it was catalogued. Of the 525 acts dated
  1 October to 28 December 2026, 48 were catalogued more than 10 days later, one
  after 71. The crawl goes by the catalogue date, `cdm:work_date_creation_legacy`.
- The SPARQL endpoint does not always give the same answer. On 2026-12-29 one
  query returned 15, 40 or 52 documents, and another sometimes returned none,
  each time with a normal 200. The crawl asks five times and combines the answers.
- CELLAR honours **conditional requests**. Sending the stored `ETag` as
  `If-None-Match` returns `304` with an empty body for an unchanged document.
  Overlapping windows are therefore nearly free: a 20-document re-crawl went
  from **2,888,710 bytes to 0**. The crawler sends the validator by default;
  `--no-conditional` turns it off to measure the difference.

### Notes from working against LangSmith

Each found by running it, 2026-12-12, SDK 0.16:

- **LangGraph's approval pause ships the brief in an error.** `interrupt()`
  ends the approval node with a `GraphInterrupt` whose repr holds the brief and
  the reasons for it, and the SDK sends a run's error as it is: its
  `hide_inputs`/`hide_outputs` hooks do not reach it. Only an anonymizer does,
  and an anonymizer replaces those hooks. regwatch's client overrides the
  SDK's error hook instead, and a test checks the bytes so an SDK change fails
  loudly.
- **An LLM span's tokens are in its metadata**, under `usage_metadata`. The
  blanket `LANGSMITH_HIDE_METADATA=true` would hide token counts and cost.
- **The SDK copies every `LANGSMITH_*` and `LANGCHAIN_*` variable** into each
  run's metadata, keys excepted, and LangGraph adds the thread id. Both are
  dropped here.
- **The SDK's switch traces on its own.** With `LANGCHAIN_TRACING_V2=true` (or
  `LANGSMITH_TRACING=true`) in the environment, LangGraph traces every run,
  unredacted, through a client nobody configured.
- **Keys belong to a region.** The US endpoint accepts this project's key; the
  EU endpoint refuses it. An EU account needs `LANGSMITH_ENDPOINT`.
- **The docs now trace into "agents"** (`LANGSMITH_AGENT_ID`), but the SDK
  still takes `LANGSMITH_PROJECT` and creates the project on the first trace.
- **`list_runs` and `read_run` are deprecated**, to be removed after
  2027-01-31. Their replacement, `client.runs.query`, is async, takes project
  ids rather than names, and returns a root run's totals only with
  `include_subtree_usage`.

## Evaluation

Three graded dimensions: the **relevance decision** (did it keep the right changes),
**citation correctness** (does every claim trace to a source), and **ungrounded claims**
(did it invent an article number). Graders live in
[`evals/graders.py`](src/regwatch/evals/graders.py) and are deterministic wherever
possible — an LLM judge is used only where judgement is genuinely needed, and has to be
calibrated against human labels first. Method in [docs/EVAL.md](docs/EVAL.md).

CI fails the build if the success rate regresses below the gate.

## Production checks

Two jobs check the deployed system with real credentials. Both run only on
`main`, never on a pull request, and reach AWS through OIDC with no AWS key
stored in GitHub ([infra/README.md](infra/README.md)).

| Job | When | What it checks | Cost per run |
|---|---|---|---|
| Smoke test, [`live.yml`](.github/workflows/live.yml) | Every push to `main`, and on demand | S3, the work queue and its dead-letter queue, the crawl schedule, the alarms, the crawler Lambda, and one real agent call on a document the crawler just confirmed | $0.0014 for the model call (one Claude Haiku 4.5 triage, 1,136 tokens), measured locally and in CI on 2026-12-05; $0.00007–$0.0006 for AWS, from measured Lambda billed durations on 2026-12-05 |
| Production eval, [`eval-live.yml`](.github/workflows/eval-live.yml) | Weekly (Mondays 05:23 UTC): the production configuration. Monthly (the 1st, 05:53 UTC): every variant | The owner's golden set against the real model. Fails when accuracy drops by more than the noise at that n, or cost per document rises by more than 25% | Not measured yet: it has not run |

**Latest production eval:** not run yet. It needs at least 20 real labels and
runs nothing, quotes nothing and gates nothing until the golden set on `main`
has them. On 2026-12-17 it had none, only 3 placeholders.

**History:** every run is kept at
`s3://<raw bucket>/eval-history/<variant>/<UTC time>-<commit>.json`, one object
per variant and run, with the date, commit, model ids, n, the per-task
outcomes and the comparison with the previous run. Nothing is overwritten.

**How a run fails.** Accuracy is compared on the tasks both runs scored. A
drop fails only when the new rate falls below the 95% Wilson interval of the
previous one at that n, since anything inside it is noise at that n. Cost per
document fails when it rises by more than 25% on the same tasks, a margin the
owner agreed on 2026-12-17 (`COST_MARGIN` in the workflow). GitHub sends a failed
scheduled run's notification to whoever last changed the workflow's cron lines.

**What the eval will cost** is not measured yet. The figures it rests on are
the real run its golden set is drawn from: 487 documents on Claude Haiku 4.5,
2026-12-05, at $0.0016 per document on average. That splits into $0.0014 for a
document triage dropped (n=475) and $0.0085 for one that got past triage
(n=12). The labelling queue puts these two kinds in equal numbers first, so a
golden set of the first 20 is about half of each.

**Scheduled workflows switch themselves off.** In a public repository GitHub
disables a scheduled workflow after 60 days with no repository activity
(GitHub's documentation, checked 2026-12-17). Nothing fails when that happens;
the runs just stop. To notice: no new object in `eval-history/` for a week, or

```bash
gh api repos/zahidhasancode/regwatch/actions/workflows --jq '.workflows[] | [.path, .state] | @tsv'
```

showing `eval-live.yml` in any state but `active`. To switch it back on:
Actions, then Production eval, then **Enable workflow**; or

```bash
gh workflow enable eval-live.yml
```

## Operating it

- [docs/RUNBOOK.md](docs/RUNBOOK.md) — replaying a failed crawl, rolling back, disabling a source
- [docs/INCIDENTS.md](docs/INCIDENTS.md) — what has broken in production, and what changed as a result

## Cost control

A hard AWS Budgets cap and a per-run token ceiling are in from the first deploy. Running
cost is tracked per brief, not just per month, because cost per unit of work is the number
that matters when traffic grows.

---

Built by [MD Zahid Hasan](https://zahid-profile.vercel.app) · Barcelona
