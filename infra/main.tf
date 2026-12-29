locals {
  name = "${var.name_prefix}-${var.environment}"
}

data "aws_caller_identity" "current" {}

# ---------------------------------------------------------------- raw store
# Fetch once, keep forever. Crawling is the slow, rate-limited, unreliable step,
# so the bytes are kept and every later stage re-runs against them for free.

resource "aws_s3_bucket" "raw" {
  bucket = "${local.name}-raw-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "raw" {
  bucket                  = aws_s3_bucket.raw.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "raw" {
  bucket = aws_s3_bucket.raw.id
  versioning_configuration {
    # Objects are content-addressed, so versioning is belt and braces against
    # an accidental overwrite rather than the mechanism for keeping history.
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "raw" {
  bucket = aws_s3_bucket.raw.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "raw" {
  bucket     = aws_s3_bucket.raw.id
  depends_on = [aws_s3_bucket_versioning.raw]

  rule {
    id     = "archive-raw"
    status = "Enabled"
    filter {}

    transition {
      days          = var.raw_ia_transition_days
      storage_class = "STANDARD_IA"
    }

    noncurrent_version_expiration {
      noncurrent_days = 90
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

# ------------------------------------------------------------------- queues
# A regulator returning a 500 must not lose the document: failures land in the
# dead-letter queue, get inspected, and are replayed from the runbook.

resource "aws_sqs_queue" "dlq" {
  name                      = "${local.name}-dlq"
  message_retention_seconds = 1209600 # 14 days, the maximum
  sqs_managed_sse_enabled   = true
}

resource "aws_sqs_queue" "work" {
  name                       = "${local.name}-work"
  visibility_timeout_seconds = var.lambda_timeout_s * 6 # AWS guidance: ≥ 6× the function timeout
  message_retention_seconds  = 345600                   # 4 days
  sqs_managed_sse_enabled    = true

  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.dlq.arn
    maxReceiveCount     = 3
  })
}

# ------------------------------------------------------------------ secrets
# Parameter Store rather than Secrets Manager: standard parameters are free,
# Secrets Manager is about $0.40 per secret per month. At this scale that
# difference is a meaningful share of the bill, and rotation is not needed yet.

resource "aws_ssm_parameter" "anthropic_api_key" {
  name        = "/${local.name}/anthropic_api_key"
  description = "Anthropic API key. Set the value outside Terraform so it never enters state."
  type        = "SecureString"
  value       = "PLACEHOLDER-SET-ME-WITH-THE-CLI"

  lifecycle {
    # Terraform state is not a secret store. The real value is written with
    # `aws ssm put-parameter --overwrite`, and Terraform never sees it again.
    ignore_changes = [value]
  }
}

# ---------------------------------------------------------------------- IAM

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${local.name}-lambda"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

data "aws_iam_policy_document" "lambda" {
  # Scoped to this project's own resources. No wildcards on resource ARNs: an
  # agent runtime with s3:* on every bucket is an incident waiting to happen.
  statement {
    sid       = "RawStoreReadWrite"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.raw.arn, "${aws_s3_bucket.raw.arn}/*"]
  }

  statement {
    sid = "WorkQueue"
    actions = [
      "sqs:SendMessage", "sqs:ReceiveMessage",
      "sqs:DeleteMessage", "sqs:GetQueueAttributes",
    ]
    resources = [aws_sqs_queue.work.arn, aws_sqs_queue.dlq.arn]
  }

  statement {
    sid       = "ReadOwnSecrets"
    actions   = ["ssm:GetParameter", "ssm:GetParameters"]
    resources = [aws_ssm_parameter.anthropic_api_key.arn]
  }

  statement {
    sid = "InvokeModels"
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    # Bedrock model ids are regional and not account-scoped, so this cannot be
    # narrowed to an ARN of ours; it is narrowed to the region instead.
    resources = ["arn:aws:bedrock:${var.region}::foundation-model/*"]
  }

  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.crawler.arn}:*", "${aws_cloudwatch_log_group.worker.arn}:*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "${local.name}-lambda"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

# ------------------------------------------------------------------ logging
# Retention is set explicitly. An unset log group retains forever, which is a
# cost that grows quietly and is nobody's job to notice.

resource "aws_cloudwatch_log_group" "crawler" {
  name              = "/aws/lambda/${local.name}-crawler"
  retention_in_days = var.log_retention_days
}

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/aws/lambda/${local.name}-worker"
  retention_in_days = var.log_retention_days
}

# ---------------------------------------------------------------- scheduling

data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "${local.name}-scheduler"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

resource "aws_iam_role_policy" "scheduler" {
  name = "${local.name}-scheduler"
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["sqs:SendMessage"]
      Resource = aws_sqs_queue.work.arn
    }]
  })
}

resource "aws_scheduler_schedule" "crawl" {
  name                         = "${local.name}-crawl"
  state                        = var.schedule_enabled ? "ENABLED" : "DISABLED"
  schedule_expression          = var.crawl_schedule
  schedule_expression_timezone = "Europe/Madrid"

  flexible_time_window {
    # The crawl is not time-critical to the minute, and a window lets AWS
    # spread load. Briefs are delivered on their own schedule, not this one.
    mode                      = "FLEXIBLE"
    maximum_window_in_minutes = 15
  }

  target {
    arn      = aws_sqs_queue.work.arn
    role_arn = aws_iam_role.scheduler.arn
    input = jsonencode({
      task = "crawl"
      days = var.crawl_days
    })
  }
}

# -------------------------------------------------------------- cost control
# In from the first deploy, not added after a surprise bill.

resource "aws_budgets_budget" "monthly" {
  name         = "${local.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "TagKeyValue"
    values = ["user:CostCentre$regwatch"]
  }

  # 30% of actual: at a $10 cap that is $3, which is already more than this
  # project should ever cost in a month.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 30
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_alert_email]
  }

  # 100% forecast: the useful one — it fires before the money is spent.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_alert_email]
  }
}

# ----------------------------------------------------------------- alerting

resource "aws_sns_topic" "alarms" {
  name = "${local.name}-alarms"
}

resource "aws_sns_topic_subscription" "alarms_email" {
  topic_arn = aws_sns_topic.alarms.arn
  protocol  = "email"
  endpoint  = var.budget_alert_email
}

# Anything in the dead-letter queue means documents are being dropped.
resource "aws_cloudwatch_metric_alarm" "dlq_not_empty" {
  alarm_name          = "${local.name}-dlq-not-empty"
  alarm_description   = "Messages are failing repeatedly and landing in the DLQ. See docs/RUNBOOK.md."
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  dimensions          = { QueueName = aws_sqs_queue.dlq.name }
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# An alarm notifies when it changes state, not while it stays in ALARM, so the
# one above sends a single email for a message that may wait 14 days. This one
# is true only between 05:00 and 06:00 UTC, so it goes back to OK and fires
# again every morning until the queue is empty. The hour is before the day's
# crawl can put anything new in the dead-letter queue (summer or winter time),
# so a fresh failure is announced once, by the alarm above.
resource "aws_cloudwatch_metric_alarm" "dlq_reminder" {
  alarm_name          = "${local.name}-dlq-reminder"
  alarm_description   = "Daily reminder: a failed message is still in the DLQ, and SQS deletes it after 14 days. See docs/RUNBOOK.md."
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]

  metric_query {
    id          = "reminder"
    label       = "Messages in the DLQ, at 05:00 UTC only"
    expression  = "IF(HOUR(dlq) == 5, dlq, 0)"
    return_data = true
  }

  metric_query {
    id = "dlq"
    metric {
      namespace   = "AWS/SQS"
      metric_name = "ApproximateNumberOfMessagesVisible"
      stat        = "Maximum"
      period      = 300
      dimensions  = { QueueName = aws_sqs_queue.dlq.name }
    }
  }
}

# The SLO: work must not sit in the queue. 30 minutes is the gap that would
# make an 08:00 brief late.
resource "aws_cloudwatch_metric_alarm" "queue_backing_up" {
  alarm_name          = "${local.name}-queue-age"
  alarm_description   = "Work has been queued for over 30 minutes; briefs will be late."
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateAgeOfOldestMessage"
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 2
  threshold           = 1800
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  dimensions          = { QueueName = aws_sqs_queue.work.name }
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# ------------------------------------------------------------------ compute
# The crawler needs no model and no API key: it only fetches documents into S3.
# That is why it can run daily from the first deploy at effectively zero cost,
# and why the agent is a separate function that runs over what it leaves behind.

resource "aws_lambda_function" "crawler" {
  function_name = "${local.name}-crawler"
  role          = aws_iam_role.lambda.arn
  handler       = "regwatch.lambdas.crawler.handler"
  runtime       = "python3.13"
  # Graviton: cheaper per millisecond and faster than x86 for this workload.
  architectures = ["arm64"]
  memory_size   = var.lambda_memory_mb
  timeout       = var.lambda_timeout_s

  filename         = "${path.module}/build/crawler.zip"
  source_code_hash = filebase64sha256("${path.module}/build/crawler.zip")

  environment {
    variables = {
      REGWATCH_BUCKET = aws_s3_bucket.raw.bucket
      LOG_LEVEL       = "INFO"
    }
  }

  depends_on = [aws_cloudwatch_log_group.crawler]
}

resource "aws_lambda_event_source_mapping" "crawler" {
  event_source_arn = aws_sqs_queue.work.arn
  function_name    = aws_lambda_function.crawler.arn

  # One message per invocation: a crawl is a long single unit of work, and
  # batching them would risk the 15-minute ceiling for no benefit.
  batch_size = 1

  # Without this, one failing message sends the whole batch round again and
  # the successful ones are reprocessed.
  function_response_types = ["ReportBatchItemFailures"]

  scaling_config {
    # One crawl at a time. The Publications Office is a shared public service
    # and concurrent crawlers would hammer it for no gain — the work is
    # rate-limited anyway.
    maximum_concurrency = 2
  }
}

# Something has to notice a failed crawl. One error is enough: the crawl runs once
# a day and SQS retries it 30 minutes apart, so the old threshold of more than
# two errors in an hour could never be reached. The handler raises when a crawl
# fails, so this sees that as well as timeouts and crashes.
resource "aws_cloudwatch_metric_alarm" "crawler_errors" {
  alarm_name          = "${local.name}-crawler-errors"
  alarm_description   = "A crawl failed. SQS retries it twice, 30 minutes apart, before the DLQ. See docs/RUNBOOK.md."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  dimensions          = { FunctionName = aws_lambda_function.crawler.function_name }
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# A document that fails on its own does not fail the crawl, so the alarm above
# never sees it. The crawler logs fetch_overdue, once per crawl, while any
# document has been failing for 10 days. No crawl runs between one day and the
# next, so the alarm returns to OK and sends the email again each day.
resource "aws_cloudwatch_log_metric_filter" "documents_overdue" {
  name           = "${local.name}-documents-overdue"
  log_group_name = aws_cloudwatch_log_group.crawler.name
  pattern        = "fetch_overdue"

  metric_transformation {
    name      = "DocumentsOverdue"
    namespace = local.name
    value     = "1"
  }
}

resource "aws_cloudwatch_metric_alarm" "documents_overdue" {
  alarm_name          = "${local.name}-documents-overdue"
  alarm_description   = "A document has failed to download for 10 days or more. See docs/RUNBOOK.md."
  namespace           = local.name
  metric_name         = aws_cloudwatch_log_metric_filter.documents_overdue.metric_transformation[0].name
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}
