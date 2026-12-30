# How this system is evaluated

The claim this project makes is not "I built an agent". It is "I know how well this agent
works, what it costs, and why". That claim rests entirely on this document being followed.

## The three dimensions

| Dimension | Question | Grader | Deterministic? |
|---|---|---|---|
| Relevance decision | Did it keep the changes that matter and drop the rest? | `relevance_decision` | Yes |
| Citation correctness | Does every claim trace to a source document? | `cites_sources` | Yes |
| Ungrounded claims | Did it invent an article or regulation number? | `no_ungrounded_claims` | Yes |

All three are deterministic on purpose. An LLM judge is reserved for brief *quality*,
which genuinely needs judgement — and it is not trusted until calibrated (below).

## The golden set

Lives in `evals/golden/`. Rules:

1. **Entries come from production.** When a user corrects the agent, that correction
   becomes a task. This is the only approved way to grow the set.
2. **Never write a task to match current behaviour.** A golden set that agrees with the
   agent measures nothing.
3. **Stratify.** Relevant and irrelevant, English and Spanish, EUR-Lex and BOE, obvious
   and borderline. Report per-language results separately — an average hides a weak language.
4. **Pin the decision, not the wording.** Expected values are booleans and document ids,
   never a model's exact sentence.
5. **Every production bug becomes a task** before the fix is merged.

Target size: 200+ real entries. A small clean set beats a large noisy one, so quality of
labelling comes first.

### Where entries come from

Two routes, both recording the same provenance on every entry: who labelled it, when,
against which profile and profile version, and which exact bytes (the document's sha256).
`provenance.origin` says which route it came by.

**`make label`: a real run, labelled blind.** The queue is drawn from a run's
`runs/decisions.jsonl`, not from whatever is in the local store, because a set drawn from
documents the agent never saw measures nothing. The order (`run_queue` in
`src/regwatch/evals/labelling.py`):

1. every document that got past triage, mixed at random with an equal number of documents
   triage dropped;
2. then the rest of the dropped documents.

The draw sorts the dropped documents by id and shuffles them with `random.Random(seed)`,
then shuffles the first block with the same generator. The default seed is `20261205`;
every label records the seed, its position in the queue and the sha256 of the decisions
file, so the queue can be rebuilt exactly.

The dropped documents are sampled because labelling only what the agent kept can find a
false positive but never a false negative. They are mixed into the first block, rather than
the kept ones going first as a group, because position would then tell the labeller what
the agent decided. **The labeller is never shown the agent's decision**: not its outcome,
its triage reason, its specialists' votes or its brief. A label anchored on the agent
measures agreement with the agent.

Because the kept documents are over-represented (all of them, against a sample of the
rest), a rate over the whole set is a rate over this sample, not over the run. Report the
two groups separately.

The text shown is checked against the sha256 of the version the agent read. A document
whose stored bytes do not match, or whose version cannot be told, is skipped, not guessed.

**Which passages matter.** A document labelled relevant that has more than one heading gets
one more question: its headings are listed by number (articles and annexes as the document
cuts them, plus *Preamble* for the text before the first), and the labeller picks the ones a
correct answer needs, e.g. `2,4-6`. The picks are stored as `expected.relevant_citations`,
each `"<doc_id> <heading>"`, and are what retrieval recall is scored against; a document-level
label alone can only say the right document came back, not the right article. Enter skips the
question, and the document then does not count towards search accuracy at all: the prompt
says so. Irrelevant documents never carry picks.

**The approval queue: labels as a by-product of reading.** Approving a brief in `make
approvals` records the document as relevant. Rejecting one requires a reason, and the reason
is the label: *not relevant* makes it a negative; *the brief misstates it* or *it cites the
wrong source* keep it a positive with the failure recorded; *not sure* keeps it unscored.
These entries can only ever expose false positives, since every brief in the queue is one
the agent already kept.

**One profile per file.** A golden-set file holding one company's labels refuses another's,
and both routes go through a lock that re-reads the file before writing, so the labeller and
the queue cannot erase each other's entries.

## Metrics

**Headline, reported in the README:**
- Task success rate — the share of tasks where every grader passed
- Latency p50 and p95, end to end
- Cost per task, mean and p95

p95 rather than the average, because the average hides exactly the users having a bad time.

**Diagnostic, used to decide what to fix:**
- Failure taxonomy — counts by `failure_kind`, ranked. Fix the top bucket, measure, repeat.
- Cost and latency by step — where the money and the milliseconds actually go
- Retry count — a rising retry rate is usually the first sign of a degraded upstream

## Running the real agent

`python scripts/run_evals.py --agent real --raw raw --out reports` runs every variant in
`src/regwatch/evals/real_agent.py` over the golden set, on a real model, and stops before any
call once `--spend-cap` (default $2.00) is spent. Unsure labels are excluded and counted.
A document counts as relevant only if a brief reached the approval queue, and a miss is
reported by where it happened: `false_negative:triage`, `false_negative:assess` or
`dropped_ungrounded`.

## Retrieval

The four retrieval variants (`bm25`, `vector`, `hybrid`, `hybrid+rerank`) are
compared on the same golden set by `make eval-retrieval`. A task counts for
recall only once its expected citations are labelled:

```json
{
  "id": "<task id>",
  "input": {"document_id": "<doc_id>", "title": "...", "query": "optional; else the title"},
  "expected": {"relevant_citations": ["<doc_id> Article 3", "<other doc_id>"]}
}
```

- A citation with an article (`<doc_id> <heading>`) has to match that article.
  A bare document id matches any chunk of the document.
- Search is scoped to the task's document unless the task sets
  `input.retrieval_filters` (the same filters as `search_regulations`).
- **Only a person labels `relevant_citations`.** A set labelled by a model,
  then used to score retrieval feeding that model, measures agreement with
  itself.

Per variant the report gives recall@1/3/5/10 and MRR over the labelled tasks,
and latency p50/p95 and cost per query over every query.

**Recall counts only where the ranking decides.** A task scoped to its document
can return only that document's chunks. A document with k chunks or fewer gives
recall@k of 1.0 to any variant that returns them all, as vector search always
does, so it would make every variant look perfect. A task therefore counts for
recall@k only when its document has more than k chunks, and for MRR only when it
has more than one. Each k has its own n, shown beside it: `0.750 (n=8)` at k=1
can sit beside `- (n=0)` at k=10. A labelled task whose document is not in the
corpus is counted (`n_missing_document`), not scored as a miss. Each
variant is run strictly: if it cannot load, or a call fails after the client's
retries, it is reported as unavailable rather than scored as BM25 under its
name. `--agent-queries` adds the query the agent makes for every crawled
document. Those are unlabelled, so they count for latency and cost only;
`--sample N` keeps N of them, spread evenly across sources and the same on
every run. The run refuses to start if its worst-case Bedrock cost is above
`--max-cost` (default $0.25).

Queries run back to back. Amazon Rerank 1.0 is limited to 20 requests a minute
in this account, so `hybrid+rerank` over more than about 20 queries is
throttled, and its p95 then includes the client's retries.

## Ablation

The headline number says how good it is. Ablation says **what each part is worth**, and
that is what makes the write-up worth reading.

Run `make eval-ablate`. Each variant turns off exactly one thing, so each delta has one
cause:

| Variant | Turns off | Question it answers |
|---|---|---|
| `no-self-correction` | the repair loop | Is self-correction paying for itself? |
| `haiku-draft` | the large drafting model | How much accuracy does the cheap model cost? |
| `sonnet-triage` | the small triage model | Is a big model wasted on triage? |

Record every ablation result in `reports/`. The before/after of one eval-driven fix is
the single most valuable paragraph in the final write-up.

## Calibrating an LLM judge

Before any judge verdict is quoted:

1. Label 100–200 examples by hand.
2. Run the judge on the same examples.
3. Measure agreement with Cohen's kappa. Below ~0.6, the rubric is the problem, not the model.
4. Re-calibrate whenever the judge model, its version, or the rubric changes.

Guard against the known biases: swap the order of pairwise comparisons and re-run to
check position bias; do not let longer answers win by default; do not use the same model
family as judge and generator.

## The CI gate

`scripts/run_evals.py --gate 0.80` exits non-zero below the threshold. It runs on every
pull request against the deterministic graders only — fast, free, and no API key.

The gate is a **regression gate**, not an absolute standard: it blocks a drop against the
current production number. Absolute thresholds get disabled the first time they are
inconvenient.

## Honesty rules for reported numbers

- Quote the n alongside every rate. `84% (n=212)`, never `84%`.
- Name the model and the date. Prices and model behaviour both move.
- If the golden set still contains placeholders, the run prints a warning — do not quote
  a number from a warned run.
- Mocked components are stated wherever the number appears, not once in a footnote.
