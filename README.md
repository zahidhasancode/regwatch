# regwatch

**An agent that watches EU and Spanish regulatory sources, decides what matters for a
given company, and drafts a cited brief that a human approves before it is sent.**

Running in production since `__LIVE_SINCE__`. Used weekly by `__N__` people.

| | |
|---|---|
| **Task success** | `__SUCCESS__`% on a golden set of `__GOLDEN_N__` real regulatory changes |
| **Latency** | p50 `__P50__`s · p95 `__P95__`s, end to end |
| **Cost** | `__COST__` per brief, down from `__COST_BEFORE__` after routing triage to a small model |
| **Evidence** | Every run traced; `__RUNS__` runs recorded; raw data in [`reports/`](reports/) |

> **Status: week 1 of 6. Nothing above is measured yet** — the placeholders are
> filled from `scripts/run_evals.py` output as the system goes live. The golden set
> currently holds placeholder tasks. See [What is actually built](#what-is-actually-built).

---

## Why this exists

Most agent projects are demos. This one is built to answer the question an engineering
manager actually asks: **what does an agent cost to run, where does the time go, and how
do you know it is right?**

So the instrumentation came first, before the agent. Every run records tokens, cost and
latency per step, which model served it, how many retries it took, and whether a human
corrected it. Every number in this README is derived from that record and can be traced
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
| Golden set | **Placeholder tasks only** — real entries pending |
| Source crawlers (EUR-Lex, BOE) | Not built |
| Agent graph (LangGraph) | Not built |
| MCP server exposing the corpus as tools | Not built |
| Approval flow and delivery | Not built |
| AWS deployment (Terraform) | Not built |

## Running it

```bash
make install        # venv + dependencies
make test           # the full suite, no network or API keys needed
make eval           # golden set against the mock agent
make eval-ablate    # baseline plus every ablation variant
```

The eval harness runs with no API key, no database and no network, so CI can gate on it.

## Evaluation

Three graded dimensions: the **relevance decision** (did it keep the right changes),
**citation correctness** (does every claim trace to a source), and **ungrounded claims**
(did it invent an article number). Graders live in
[`evals/graders.py`](src/regwatch/evals/graders.py) and are deterministic wherever
possible — an LLM judge is used only where judgement is genuinely needed, and has to be
calibrated against human labels first. Method in [docs/EVAL.md](docs/EVAL.md).

CI fails the build if the success rate regresses below the gate.

## Operating it

- [docs/RUNBOOK.md](docs/RUNBOOK.md) — replaying a failed crawl, rolling back, disabling a source
- [docs/INCIDENTS.md](docs/INCIDENTS.md) — what has broken in production, and what changed as a result

## Cost control

A hard AWS Budgets cap and a per-run token ceiling are in from the first deploy. Running
cost is tracked per brief, not just per month, because cost per unit of work is the number
that matters when traffic grows.

---

Built by [MD Zahid Hasan](https://zahid-profile.vercel.app) · Barcelona
