# Architecture

## Shape

```
EventBridge Scheduler (hourly)
      │
      ▼
  Lambda: source crawlers ───────────► S3 (raw documents, versioned)
      │                                        │
      ▼                                        ▼
    SQS ──► DLQ                      Postgres + pgvector
      │                               chunks, metadata, valid_from / valid_to
      ▼
  Agent worker (Lambda, or Fargate if a run outgrows 15 minutes)
      triage ──► retrieve ──► assess ──► draft ──► cite-check
      (small model)                      (large model)
      │
      ▼
  Approval queue ──► human approves ──► SES
      │
      ▼
  Traces · CloudWatch alarms · AWS Budgets hard cap
```

## Why each piece

**EventBridge, not cron on a box.** Nothing to keep alive, and a missed schedule is
visible in CloudWatch rather than silent.

**S3 holds the raw document, versioned.** Crawling is the expensive, rate-limited,
unreliable step. Fetch once, keep forever, and every later stage can be re-run against
the same bytes. Re-running an agent change over last month's documents costs nothing.

**SQS with a dead-letter queue.** A regulator returning a 500 must not lose the document.
Failures land in the DLQ, get inspected, and are replayed with a runbook command.

**Postgres with pgvector, not a dedicated vector database.** One store for chunks,
metadata, run records and approvals means one backup, one connection, one set of
transactions. The corpus is far too small to need anything specialised, and `valid_from`
/ `valid_to` columns let an expired rule be filtered out at query time rather than
re-indexed away.

**Two models, routed.** Triage runs on every document and decides "could this possibly
matter" — high volume, easy call, small model. Drafting runs on the few that survive and
needs to be good. Routing is the main cost lever, and the ablation measures what it costs
in accuracy.

**Approval queue before delivery.** The agent has no send tool at all. This is a
structural choice, not a configuration one: a compromised or confused model cannot email
a client because the capability is absent.

## Trust boundaries

| Input | Trusted? | Handling |
|---|---|---|
| Source documents from regulators | **No** | Delimited as data; never promoted to instructions |
| Tool output | **No** | Schema-validated before it re-enters a prompt |
| Company profile | Yes | Supplied by the user at sign-up |
| Model output | **No** | Validated against a schema; citations checked against retrieved sources |

Optional LangSmith tracing sends a run's shape, ids, votes, tokens and cost to a third
party, and never the profile, the source text, the prompts or the model's words. What
crosses that boundary is an allow-list in `agent/tracing.py`, listed in the README.

A regulatory PDF can contain text aimed at the agent. The defence is architectural: the
model has no capability worth hijacking. The injection suite in
`evals/golden/adversarial.json` keeps this honest as a regression test.

## Cost controls

Built in from the first deploy, not added after a surprise bill:

- **AWS Budgets** hard cap with an alarm well below it
- **Per-run token ceiling** — a run that exceeds it is abandoned and recorded as failed
- **Per-brief cost tracked** in telemetry, so cost per unit of work is visible as traffic grows
- Lambda over always-on compute; RDS `t4g.micro`; S3 lifecycle rules on raw documents

Target: under €30/month at the pilot scale.

## What is deliberately not here

- **No Kubernetes.** The workload is scheduled and bursty. Lambda is a better fit and far
  cheaper, and "I chose not to use K8s and here is why" is a better answer than using it.
- **No fine-tuned model.** Relevance depends on the company profile, which changes per
  user. Prompting plus retrieval handles that; a fine-tune would freeze it.
- **No streaming.** Briefs are produced on a schedule and read later. Time-to-first-token
  does not matter here, so the complexity is not justified.
