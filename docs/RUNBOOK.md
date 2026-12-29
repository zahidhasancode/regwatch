# Runbook

What to do when something is wrong. Written for the person on call, who is currently
also the person who wrote it — so it assumes nothing and spells out the commands.

## Is the crawl running?

```bash
aws lambda invoke --function-name regwatch-dev-crawler \
  --cli-binary-format raw-in-base64-out --payload '{"days":3,"limit":5}' /tmp/out.json
cat /tmp/out.json

aws logs tail /aws/lambda/regwatch-dev-crawler --since 24h --format short \
  | grep -E "crawl_complete|crawl_failed"
```

A healthy run logs `crawl_complete` with `failed: 0`. A run where
`not_modified` equals `discovered` means nothing changed, which is the normal
state most days — not a fault.

`failed` counts documents that could not be fetched. They are kept in
`state/eur-lex-eng-failed.json` in the bucket and tried again by every crawl, also after
the 10-day window has passed them.

## Documents are overdue

The `regwatch-dev-documents-overdue` email means at least one document has failed for 10
days or more. It comes again after each daily crawl until the list is clear.

1. See which ones, and since when:

   ```bash
   aws s3 cp "s3://$REGWATCH_BUCKET/state/eur-lex-eng-failed.json" -
   ```

2. Read the reason in the `fetch_failed` lines of the last crawl. A 404 means EUR-Lex has
   neither the XHTML nor the PDF, so open the document's `eurlex_url` and look.
3. If it will never be available, take its entry out of the file and upload it again.

## Documents are missing

Fetch everything catalogued in the last 30 days that is not in the bucket yet. This runs on
your machine, because a window that long can pass the Lambda's 300-second timeout.
Documents already held are not downloaded again:

```bash
python scripts/crawl.py --s3 "$REGWATCH_BUCKET" --days 30 --limit 500
```

EUR-Lex publishes a few documents only as a PDF. They are stored, and the agent sees the
title, but nothing here reads the text of a PDF yet.

## A crawl failed

The `regwatch-dev-crawler-errors` email means one crawl attempt failed. SQS tries it
twice more, 30 minutes apart, and only then moves the message to the dead-letter queue.

1. Read the error while it is fresh. The logs are kept for 30 days:

   ```bash
   aws logs tail /aws/lambda/regwatch-dev-crawler --since 3h --format short \
     | grep -A 30 crawl_failed
   ```

   A timeout or a crash logs no `crawl_failed`; look for `Task timed out` or `[ERROR]`.
2. If a later attempt logged `crawl_complete`, there is nothing to repair.
3. If all three failed, `regwatch-dev-dlq-not-empty` follows about 90 minutes after the
   first attempt. Go to "Messages in the dead-letter queue".

To check that the alarm still works, give the function a message it cannot read. This
does not touch the queue; it should send one email within a few minutes:

```bash
aws lambda invoke --function-name regwatch-dev-crawler \
  --cli-binary-format raw-in-base64-out \
  --payload '{"Records":[{"messageId":"drill","body":"not json"}]}' /tmp/out.json
```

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

`regwatch-dev-dlq-not-empty` sends one email when a message arrives.
`regwatch-dev-dlq-reminder` sends another at about 05:00 UTC every day until the queue is
empty. SQS deletes the message after 14 days, whether or not anyone has read it.

```bash
# look before replaying — the cause is usually in the message
aws sqs receive-message --queue-url "$REGWATCH_DLQ_URL" --max-number-of-messages 10
```

Replay once the cause is fixed. This moves every message back to the work queue, so
the dead-letter queue is empty afterwards and the reminder stops:

```bash
aws sqs start-message-move-task --source-arn "$(aws sqs get-queue-attributes \
  --queue-url "$REGWATCH_DLQ_URL" --attribute-names QueueArn \
  --query Attributes.QueueArn --output text)"
```

Replaying a crawl is safe even if a later one has already covered the same days:
documents that have not changed are not downloaded again.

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
