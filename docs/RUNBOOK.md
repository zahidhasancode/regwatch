# Runbook

What to do when something is wrong. Written for the person on call, who is currently
also the person who wrote it — so it assumes nothing and spells out the commands.

## Is the crawl running?

```bash
aws lambda invoke --function-name regwatch-dev-crawler \
  --cli-binary-format raw-in-base64-out --payload '{"days":3,"limit":5}' /tmp/out.json
cat /tmp/out.json

aws logs tail /aws/lambda/regwatch-dev-crawler --since 24h --format short \
  | grep crawl_complete
```

A healthy run logs `crawl_complete` with `failed: 0`. A run where
`not_modified` equals `discovered` means nothing changed, which is the normal
state most days — not a fault.

## Health check

```bash
make eval                      # does the agent still pass the golden set?
aws sqs get-queue-attributes \
  --queue-url "$REGWATCH_QUEUE_URL" \
  --attribute-names ApproximateNumberOfMessages ApproximateAgeOfOldestMessage
```

Queue age above 30 minutes means briefs will miss the 08:00 delivery.

## Briefs did not go out this morning

1. Check the scheduler fired: CloudWatch → EventBridge → rule invocations.
2. Check the DLQ. Anything in it means documents failed processing — see below.
3. Check the budget alarm. A tripped cost cap stops the worker by design.
4. If the agent is healthy and the queue is empty, there may genuinely have been no
   relevant changes. Confirm against the source before assuming a fault.

## Messages in the dead-letter queue

```bash
# look before replaying — the cause is usually in the message
aws sqs receive-message --queue-url "$REGWATCH_DLQ_URL" --max-number-of-messages 10
```

Replay once the cause is fixed:

```bash
aws sqs receive-message --queue-url "$REGWATCH_DLQ_URL" --max-number-of-messages 10 \
  | jq -r '.Messages[].Body' \
  | while read -r body; do
      aws sqs send-message --queue-url "$REGWATCH_QUEUE_URL" --message-body "$body"
    done
```

Note that a message which cannot be parsed will fail again however often it is
replayed; the handler reports it as a batch item failure precisely so it lands
in the DLQ instead of looping. Fix the sender, not the message.

If the same document fails repeatedly, disable that source rather than letting it fill
the DLQ, and open an entry in `docs/INCIDENTS.md`.

## A source changed its format

Most likely failure in this system: regulators redesign their sites without notice.

1. The crawler's parse test will fail first — that is what it is for.
2. Fix the parser; add the new layout to the parser's test fixtures.
3. Re-run that source over the last 7 days from S3 — the raw documents are already
   stored, so no re-crawl is needed.

## Cost spike

1. `make report` and look at `cost_by_step` — a single step is usually responsible.
2. Common causes, in order of likelihood: retry loop on a failing tool; a source
   returning much larger documents; prompt caching silently stopped working.
3. The per-run token ceiling should have caught it. If it did not, lower it and add a
   test.

## Rolling back

Deployments are Terraform and container images; roll back by redeploying the previous
image tag. Database migrations are forward-only, so a rollback must be safe against the
newer schema — which is why migrations only add, never drop, within a release.

## Disabling a source

Set the source's `enabled` flag to false and redeploy. Do not delete it: the historical
documents stay valid and the golden set may reference them.

## Rotating credentials

All secrets live in AWS Secrets Manager; nothing is in the repo or in environment files
that are committed. Rotate in Secrets Manager; the worker picks up the new value on its
next cold start, so force one by redeploying.
