"""The alarm settings that let a crawl fail unseen on 2026-12-06.

Read from the Terraform source, because CI has no AWS credentials to plan with.
"""

from __future__ import annotations

import re
from pathlib import Path

INFRA = Path(__file__).parents[1] / "infra"
MAIN = (INFRA / "main.tf").read_text()


def block(kind: str, name: str, text: str = MAIN) -> str:
    """The body of one top-level block, which `terraform fmt` closes at column 0."""
    found = re.search(rf'^{kind} "?{name}"? {{\n(.*?)^}}', text, re.M | re.S)
    assert found, f"{kind} {name} is not in the Terraform"
    return found[1]


def number(body: str, key: str) -> int:
    return int(re.search(rf"^ *{key} *= *(\d+)", body, re.M)[1])


def test_one_failed_crawl_trips_the_errors_alarm():
    """It needed three errors in an hour, but SQS retries come 30 minutes apart,
    so a daily crawl could not reach it however often it failed."""
    alarm = block("resource", 'aws_cloudwatch_metric_alarm" "crawler_errors')
    assert re.search(r'metric_name *= "Errors"', alarm)
    assert re.search(r'comparison_operator *= "GreaterThanThreshold"', alarm)
    assert number(alarm, "threshold") == 0
    assert "aws_sns_topic.alarms.arn" in alarm


def test_a_waiting_dead_letter_is_announced_every_day():
    """An alarm notifies on a change of state only, so this one has to return to
    OK each day, which the hour in the expression does."""
    alarm = block("resource", 'aws_cloudwatch_metric_alarm" "dlq_reminder')
    assert re.search(r'expression *= "IF\(HOUR\(dlq\) == \d+, dlq, 0\)"', alarm)
    assert "aws_sqs_queue.dlq.name" in alarm
    assert "aws_sns_topic.alarms.arn" in alarm


def test_a_document_that_keeps_failing_sends_an_email():
    """The filter matches a word in the crawler's log, so the two must agree."""
    pattern = re.search(
        r'pattern *= "(\w+)"',
        block("resource", 'aws_cloudwatch_log_metric_filter" "documents_overdue'),
    )[1]
    crawler = (INFRA.parent / "src/regwatch/lambdas/crawler.py").read_text()
    assert f'"event": "{pattern}"' in crawler
    alarm = block("resource", 'aws_cloudwatch_metric_alarm" "documents_overdue')
    assert number(alarm, "threshold") == 0
    assert "aws_sns_topic.alarms.arn" in alarm


def test_logs_outlive_the_failed_message():
    dlq_s = number(block("resource", 'aws_sqs_queue" "dlq'), "message_retention_seconds")
    variables = (INFRA / "variables.tf").read_text()
    log_days = number(block("variable", "log_retention_days", variables), "default")
    assert log_days * 86_400 > dlq_s
