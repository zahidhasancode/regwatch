# Infrastructure

Terraform for the AWS side. Applied in `eu-south-2` since 29 November 2026 —
see the account note below before running anything that costs money.

## Before you deploy: which account?

`var.aws_profile` has **no default**, deliberately. A stray `terraform apply`
must not land in whichever account happens to be configured on the machine.
Name the profile on purpose, and check which account it points at first:

```bash
aws sts get-caller-identity --profile <your-profile>   # check the account id
```

## What gets created

| Resource | Why | Rough cost |
|---|---|---|
| S3 bucket, versioned, IA after 30 days | Raw documents: fetch once, keep forever | cents |
| SQS queue + dead-letter queue | A regulator's 500 must not lose a document | free tier |
| SSM SecureString parameter | API key. Parameter Store is free; Secrets Manager is ~$0.40/secret/month | free |
| EventBridge schedule | Daily crawl, 06:30 Madrid; `var.schedule_enabled` turns it on (it is on) | free |
| IAM role, least privilege | Scoped to this project's own ARNs | free |
| CloudWatch log groups, 30-day retention | Retention set explicitly — unset means forever, and forever costs. Longer than the dead-letter queue's 14 days, so the logs outlast a failed message | cents |
| AWS Budget $10, 30% actual + 100% forecast | Fires *before* the money is spent | free |
| SNS topic + 4 alarms | DLQ not empty, and a daily reminder while it stays that way; queue older than 30 minutes; a crawl failed | free tier |
| GitHub OIDC provider + `regwatch-ci` role (`ci.tf`) | The live workflow reaches AWS with no stored secret | free |

No database yet. Postgres is the one genuinely expensive piece (~€12–15/month
even at `t4g.micro`), and there is nothing to keep in it until approvals and
subscribers exist. The raw store is S3 and the search index is rebuilt in
process. Adding it later is a change to this file, not a migration.

## What this actually costs

Measured, not estimated: **month-to-date AWS spend on this project is $0.00.**
S3 holds 2.9 MB, which is about $0.00007 a month. SQS, EventBridge, SNS,
Budgets and Lambda all sit inside the free tier at this volume.

The only real cost is model tokens, and it is set by how many documents are
triaged:

| Setup | Documents/month | Cost/month |
|---|---|---|
| Daily crawl, 1-day window (~13/day) | ~400 | **~$1.35** |
| Daily crawl, 14-day window (~50/day) | ~1,500 | ~$5.00 |

Triage is the lever: a cheap model reads every document at roughly $0.0014
each, and only what survives reaches the expensive one. The first row is the
intended configuration.

The budget is $10 with an alert at 30%, so a warning arrives at $3 — already
more than this should ever cost.

## Deploying

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars   # set YOUR profile and email
terraform init
terraform plan                                  # read this properly
terraform apply
```

Then write the real API key, which Terraform never sees. `read -s` prompts for it
silently, so it lands neither on screen nor in shell history:

```bash
read -s K && aws ssm put-parameter --profile <your-profile> \
  --name "$(terraform output -raw api_key_parameter)" \
  --type SecureString --value "$K" --overwrite; unset K
```

This used to show `--value "sk-ant-..."`, and that example was once pasted in
verbatim. `scripts/run_agent.py` now refuses a placeholder before the first call
rather than failing on a 401 inside the run.

And confirm the SNS subscription email, or no alarm will reach you.

```bash
terraform output env_file >> ../.env
```

## After every apply: `make smoke`

`terraform apply` succeeding says the API calls worked, not that the system
does. Run the smoke test straight after every apply:

```bash
make install-agent                        # once: the agent check needs the Anthropic SDK
AWS_PROFILE=<your-profile> make smoke     # from the repository root
```

It checks the deployed stack end to end and writes `reports/smoke.json`:

| Check | What it does |
|---|---|
| `s3` | Puts, reads back and deletes a canary under `smoke/`, deleting the exact version so the versioned bucket keeps nothing |
| `sqs` | Sends a canary to the work queue and waits for the crawler Lambda to log that it received it: queue, event source mapping and function, the real path |
| `dlq` | The dead-letter queue is empty |
| `schedule` | The crawl schedule exists and is `ENABLED` |
| `alarms` | The dead-letter queue, queue age and crawler error alarms exist and none is in `ALARM` |
| `crawler` | Invokes the crawler on a one-document window, then finds that document in the bucket |
| `agent` | Runs the agent once on that document, as `scripts/run_agent.py` does (Claude Haiku 4.5, the LexFlow AI profile), with the API key read from Parameter Store. Passes only if the trace in `reports/smoke.runs.jsonl` records a real Claude model id and a billed cost |

Each line prints PASS or FAIL with the measured latency, and the command exits
non-zero if anything failed. It never receives from the work queue: the Lambda
consumes it, and a test that took messages would race the Lambda and use up a
real message's retries before the dead-letter queue.

`agent` is the one check that costs money: one triage call on an EUR-Lex
document measured $0.0014 and 2.4 s (2026-12-05). Its spend is capped by
`--agent-cap`, $0.05 by default. The cap is checked before every model call,
and a run that reaches it fails the check rather than passing on a partial
result. The key is never printed: a missing or placeholder value fails with
its length, not its contents.

The checks need a crawler built from this repository: the canary and the
`doc_ids` in the crawl summary are recent. If `sqs` or `crawler` fails with
"predates", rebuild with `scripts/build_lambda.sh` and apply.

## CI access: `ci.tf`, `.github/workflows/live.yml` and `eval-live.yml`

The live workflow runs `make smoke` on every push to `main` and on manual
dispatch; the production eval runs the golden set against the real model
weekly and monthly. Neither holds an AWS key: each asks GitHub for a
short-lived OIDC token and exchanges it for the `regwatch-ci` role's
credentials, which last 15 minutes for the smoke test and an hour for the eval.

- **Trust.** The role accepts a token only if its audience is
  `sts.amazonaws.com` and its subject is exactly this repository's `main`
  branch (`var.github_oidc_subject` plus `:ref:refs/heads/main`). Pull
  requests carry a `pull_request` subject and other branches their own ref, so
  neither can assume it. The subject uses GitHub's immutable form, with the
  numeric owner and repository ids, so a recreated repository of the same name
  does not match.
- **Permissions.** Exactly the calls `scripts/smoke.py` and
  `scripts/eval_live.py` make, on exactly these resources: write and delete
  under `smoke/`, read `raw/` (every source), list only `raw/` and
  `eval-history/`, read and write `eval-history/` (no delete: the history is
  append-only), send to the work queue, read the DLQ depth, search the
  crawler's log group, invoke the crawler, read the schedule and the three
  alarms, and read the API key parameter for the model calls. It cannot change
  infrastructure. The key is decrypted with the AWS managed `aws/ssm` key,
  whose key policy already allows that through Parameter Store, so the role
  has no KMS permission of its own.
- **The role ARN** is the repository secret `REGWATCH_CI_ROLE_ARN`. It is not a
  credential: it grants nothing without a token that passes the trust policy,
  so no credential is stored in GitHub. It is a secret only so that GitHub
  masks it. The runner prints a step's inputs in the log header before
  `mask-aws-account-id` can act. A repository variable is printed as is, and on
  a public repository that log is public. The first live run did exactly that.
  Set the secret once after the first apply:

  ```bash
  gh secret set REGWATCH_CI_ROLE_ARN --body "$(terraform output -raw ci_role_arn)"
  ```

## Notes

- **EU region is enforced** by a variable validation. This project handles EU
  regulatory data and should not leave the EU.
- **The API key is never in Terraform state.** The parameter is created with a
  placeholder and `ignore_changes = [value]`; the real value is written with the
  CLI. Terraform state is not a secret store.
- **State is local** until there is a second person or a CI deploy. An S3
  backend with locking is the right answer then; it is ceremony now. The
  commented block in `versions.tf` is ready.
- **Everything is tagged `CostCentre=regwatch`**, and the budget filters on that
  tag, so the cost-per-brief figure can be reconciled against the real bill.

## Tearing down

```bash
terraform destroy
```

The S3 bucket is versioned, so empty it first if destroy complains.
