variable "aws_profile" {
  description = <<-EOT
    Named AWS CLI profile to deploy with.

    Set this deliberately. There is no default, so a stray `terraform apply`
    cannot land in whichever account happens to be configured — this project is
    personal and must not be deployed into an employer's or a former company's
    account.
  EOT
  type        = string
}

variable "region" {
  description = "AWS region. eu-south-2 (Spain) and eu-west-1 (Ireland) keep data in the EU, which this project needs."
  type        = string
  default     = "eu-south-2"

  validation {
    condition     = startswith(var.region, "eu-")
    error_message = "regwatch handles EU regulatory data and must deploy to an EU region."
  }
}

variable "environment" {
  description = "Environment name, used in resource names and tags."
  type        = string
  default     = "dev"
}

variable "name_prefix" {
  description = "Prefix for all resource names."
  type        = string
  default     = "regwatch"
}

# ----------------------------------------------------------------- behaviour

variable "crawl_schedule" {
  description = <<-EOT
    When the crawler runs. Daily, not hourly: the Official Journal publishes
    once a day, so 24 crawls bought nothing and cost 24x the invocations.
    06:30 Madrid puts documents in the store before anyone reads a brief.
  EOT
  type        = string
  default     = "cron(30 6 * * ? *)"
}

variable "schedule_enabled" {
  description = <<-EOT
    Whether the crawl schedule is live.

    Off by default. A schedule with no consumer fills the queue with messages
    nobody reads and trips the queue-age alarm, which is noise and a small
    standing cost for no benefit. Turn it on with the Lambda handlers.
  EOT
  type        = bool
  default     = false
}

variable "crawl_days" {
  description = <<-EOT
    How many days back each crawl looks.

    Counted from the day a document was catalogued, not its own date. Wider than
    the schedule interval on purpose: the catalogue does not always list
    everything it has, so each document gets several chances. Overlap is free
    because the raw store is content-addressed.
  EOT
  type        = number
  default     = 10
}

variable "lambda_memory_mb" {
  description = "Lambda memory. More memory buys proportionally more CPU, so a larger size is often cheaper per run, not dearer."
  type        = number
  default     = 1024
}

variable "lambda_timeout_s" {
  description = "Lambda timeout. The SPARQL discovery query alone has taken 5s, and a crawl fetches many documents behind a rate limiter."
  type        = number
  default     = 300
}

# -------------------------------------------------------------- cost control

variable "monthly_budget_usd" {
  description = <<-EOT
    Monthly budget ceiling. Set low on purpose: this project is meant to run
    for a euro or two a month, so a $10 cap means an alert arrives while the
    bill is still trivial rather than after it is not.
  EOT
  type        = number
  default     = 10
}

variable "budget_alert_email" {
  description = "Where budget and alarm notifications go."
  type        = string
}

variable "log_retention_days" {
  description = <<-EOT
    CloudWatch log retention. Never leave this unset — indefinite retention is a
    quiet, permanent cost. Longer than the 14 days the dead-letter queue keeps a
    message, so the logs that explain a failure outlive the failed message. At
    14 days they expired together, and the cause of the 2026-12-06 failure went
    with them (docs/INCIDENTS.md).
  EOT
  type        = number
  default     = 30

  validation {
    condition     = var.log_retention_days > 14
    error_message = "Logs must outlive the dead-letter queue's 14-day message retention."
  }
}

variable "raw_ia_transition_days" {
  description = "Days before raw documents move to Infrequent Access. They are written once and rarely re-read."
  type        = number
  default     = 30
}

# ------------------------------------------------------------------------- CI

variable "github_oidc_subject" {
  description = <<-EOT
    The repository part of the `sub` claim in GitHub's OIDC tokens for this
    repository. The CI role trusts this plus `:ref:refs/heads/main`, nothing else.

    Repositories created on GitHub after 15 July 2026 emit the immutable form,
    with the numeric owner and repository ids after the names, so a deleted and
    recreated repository of the same name cannot mint matching tokens. Read the
    current value with:
      gh api repos/OWNER/REPO/actions/oidc/customization/sub --jq .sub_claim_prefix
  EOT
  type        = string
  default     = "repo:zahidhasancode@72700517/regwatch@1484906650"

  validation {
    condition     = startswith(var.github_oidc_subject, "repo:") && !strcontains(var.github_oidc_subject, "*")
    error_message = "Must be an exact repo: subject prefix, with no wildcard."
  }
}
