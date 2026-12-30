# ------------------------------------------------------------------- CI access
# The live workflow (.github/workflows/live.yml) reaches AWS through GitHub's
# OIDC provider. GitHub signs a short-lived token for each job, STS exchanges it
# for this role's credentials, and nothing long-lived is stored in GitHub.
#
# The repository is public, so the trust policy is the boundary. It accepts a
# token only when the audience is STS and the subject is this repository's
# main branch. Pushes to main, manual runs on main and scheduled runs all carry
# that subject. A pull request carries `...:pull_request`, and a manual run on
# another branch carries that branch's ref, so neither can assume the role,
# whatever the workflow file says.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
  # No thumbprint_list. IAM validates GitHub's certificate against its own
  # library of trusted root CAs, and the attribute is optional in provider v6.
}

data "aws_iam_policy_document" "ci_assume" {
  statement {
    sid     = "GitHubActionsOnMainOnly"
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    # StringEquals, not StringLike: one exact subject, no wildcards.
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["${var.github_oidc_subject}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "ci" {
  name               = "${var.name_prefix}-ci"
  description        = "Assumed by GitHub Actions on main to run the live smoke test and the production eval."
  assume_role_policy = data.aws_iam_policy_document.ci_assume.json
  # One hour is the default; a smoke run takes minutes, and the workflow asks
  # for the 15-minute minimum anyway.
  max_session_duration = 3600
}

# Exactly what scripts/smoke.py and scripts/eval_live.py call, on exactly these
# resources. Nothing here can change infrastructure or touch anything outside
# this project. The one secret it can read is the API key, for the agent
# check's model call and the production eval's. The only objects it can write
# are the smoke canaries and the eval history.
data "aws_iam_policy_document" "ci" {
  statement {
    sid = "SmokeCanaryObjects"
    # Versioned get and delete: the canary is removed by exact version, so the
    # bucket keeps no trace of it.
    actions   = ["s3:PutObject", "s3:GetObjectVersion", "s3:DeleteObjectVersion"]
    resources = ["${aws_s3_bucket.raw.arn}/smoke/*"]
  }

  statement {
    sid = "ReadCrawledDocuments"
    # Every source: the smoke test reads EUR-Lex, and the production eval
    # indexes the whole corpus, BOE included, as the real run did.
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.raw.arn}/raw/*"]
  }

  statement {
    sid = "ListCorpusAndEvalHistory"
    # Listing, under two prefixes only: the corpus is found by listing raw/,
    # and the previous eval by listing eval-history/<variant>/.
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.raw.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["raw/*", "eval-history/*"]
    }
  }

  statement {
    sid = "EvalHistory"
    # Read the previous run's record and write this one's. No delete: the
    # history is append-only, and versioning keeps an overwrite recoverable.
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.raw.arn}/eval-history/*"]
  }

  statement {
    sid       = "WorkQueueCanary"
    actions   = ["sqs:GetQueueUrl", "sqs:SendMessage"]
    resources = [aws_sqs_queue.work.arn]
  }

  statement {
    sid       = "DeadLetterQueueDepth"
    actions   = ["sqs:GetQueueUrl", "sqs:GetQueueAttributes"]
    resources = [aws_sqs_queue.dlq.arn]
  }

  statement {
    sid       = "CanaryAcknowledgement"
    actions   = ["logs:FilterLogEvents"]
    resources = [aws_cloudwatch_log_group.crawler.arn]
  }

  statement {
    sid       = "InvokeCrawler"
    actions   = ["lambda:InvokeFunction"]
    resources = [aws_lambda_function.crawler.arn]
  }

  statement {
    sid       = "ReadSchedule"
    actions   = ["scheduler:GetSchedule"]
    resources = [aws_scheduler_schedule.crawl.arn]
  }

  statement {
    sid     = "ReadAlarms"
    actions = ["cloudwatch:DescribeAlarms"]
    resources = [
      aws_cloudwatch_metric_alarm.dlq_not_empty.arn,
      aws_cloudwatch_metric_alarm.queue_backing_up.arn,
      aws_cloudwatch_metric_alarm.crawler_errors.arn,
    ]
  }

  statement {
    sid = "ReadApiKey"
    # No kms:Decrypt statement: the parameter is encrypted with the AWS managed
    # key aws/ssm, whose key policy already lets any principal in the account
    # decrypt through Parameter Store. ReadOwnSecrets in main.tf relies on the
    # same thing.
    actions   = ["ssm:GetParameter"]
    resources = [aws_ssm_parameter.anthropic_api_key.arn]
  }
}

resource "aws_iam_role_policy" "ci" {
  name   = "${var.name_prefix}-ci"
  role   = aws_iam_role.ci.id
  policy = data.aws_iam_policy_document.ci.json
}
