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
