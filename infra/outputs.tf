output "account_id" {
  description = "The account this was deployed into. Check it is the one you meant."
  value       = data.aws_caller_identity.current.account_id
}

output "region" {
  value = var.region
}

output "raw_bucket" {
  description = "S3 bucket holding fetched documents. Set REGWATCH_BUCKET to this."
  value       = aws_s3_bucket.raw.bucket
}

output "work_queue_url" {
  description = "Set REGWATCH_QUEUE_URL to this."
  value       = aws_sqs_queue.work.url
}

output "dlq_url" {
  description = "Set REGWATCH_DLQ_URL to this. The runbook replays from here."
  value       = aws_sqs_queue.dlq.url
}

output "api_key_parameter" {
  description = "Write the real key with: aws ssm put-parameter --name <this> --type SecureString --value <key> --overwrite"
  value       = aws_ssm_parameter.anthropic_api_key.name
}

output "alarm_topic_arn" {
  value = aws_sns_topic.alarms.arn
}

output "env_file" {
  description = "Paste into .env once the stack exists."
  value       = <<-EOT
    AWS_REGION=${var.region}
    REGWATCH_BUCKET=${aws_s3_bucket.raw.bucket}
    REGWATCH_QUEUE_URL=${aws_sqs_queue.work.url}
    REGWATCH_DLQ_URL=${aws_sqs_queue.dlq.url}
  EOT
}

output "crawler_function" {
  description = "Invoke manually: aws lambda invoke --function-name <this> --payload '{}' out.json"
  value       = aws_lambda_function.crawler.function_name
}

output "ci_role_arn" {
  description = "The role .github/workflows/live.yml assumes. Store it as the repository secret REGWATCH_CI_ROLE_ARN, so GitHub masks it in logs."
  value       = aws_iam_role.ci.arn
}
