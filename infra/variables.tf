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
  description = "EventBridge schedule for the crawler. Hourly is well inside what the Publications Office tolerates; the crawl is cheap because unchanged documents are detected by hash."
  type        = string
  default     = "rate(1 hour)"
}

variable "crawl_days" {
  description = <<-EOT
    How many days back each crawl looks.

    Deliberately wider than the schedule interval: EUR-Lex document dates are
    not Official Journal publication dates, so a narrow window silently misses
    documents. Overlap is free because the raw store is content-addressed.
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
  description = "Hard monthly budget. Alerts fire well below it; this exists so a runaway loop cannot produce a surprise bill."
  type        = number
  default     = 40
}

variable "budget_alert_email" {
  description = "Where budget and alarm notifications go."
  type        = string
}

variable "log_retention_days" {
  description = "CloudWatch log retention. Never leave this unset — indefinite retention is a quiet, permanent cost."
  type        = number
  default     = 14
}

variable "raw_ia_transition_days" {
  description = "Days before raw documents move to Infrequent Access. They are written once and rarely re-read."
  type        = number
  default     = 30
}
