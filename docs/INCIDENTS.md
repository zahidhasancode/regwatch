# Incidents

Everything that has broken in production, what it looked like, and what changed as a
result. This file is deliberately public: having operated something is the part of the
work that cannot be faked, and an empty incident log on a live system means nobody is
looking.

One entry per incident. Keep them short. Write them the day it happens.

## Template

```
## YYYY-MM-DD — one-line summary

**Impact.** Who or what was affected, and for how long.
**Detected by.** The alarm, a user, or noticed by chance (say so if it was chance).
**Cause.** What actually caused it, not what was first assumed.
**Fix.** What changed.
**Follow-up.** The test or alarm added so it is caught next time.
```

---

## 2026-12-25 — the daily crawl had been missing documents since it started

**Impact.** On 29 December, 37 of the 227 acts catalogued in the last 30 days were not in the
bucket. 32 had never been fetched. The other five, dated 18 December, failed every day until
the crawl stopped asking for them after 28 December. Every crawl involved reported success.
All 37 were fetched on 29 December.

**Detected by.** Chance, on 25 December, while checking which documents the failed crawl of
6 December might have lost. That check found 15; fetching everything with the corrected
crawl found the rest.

**Cause.** Three separate ones:

- The crawl searched by the date of the act. EUR-Lex catalogued the 32 between 7 and 152
  days after their dates. 28 of them had already left the 10-day window by then, and the
  other four were in it for only a few crawls.
- The catalogue gives different answers to the same question, always as a normal 200. On 29
  December one query returned 15, 40 or 52 documents, and another 0, 11 or 15.
- The five exist only as a PDF of a type the crawler did not ask for. A failed document was
  counted, but no alarm saw the count, and nothing asked again once the window had passed.

**Fix.** The crawl searches by the date a document was catalogued, asks five times and
combines the answers, and takes the PDF when there is no XHTML. No documents at all in a
10-day window is now a failed crawl.

**Follow-up.** A document that fails is remembered and tried by every crawl until it
downloads, and an email is sent once it has failed for 10 days. Tests cover each cause
(`tests/test_sources.py`, `tests/test_lambda_crawler.py`), and the runbook has the command
that fetches what is missing.

---

## 2026-12-06 — the daily crawl failed, and nobody acted on it for 19 days

All times are UTC.

**Impact.** The crawl failed on all three attempts (05:30, 06:00 and 06:30 UTC), so
nothing was fetched that day. Its message reached the dead-letter queue at about 07:00
and stayed there until SQS deleted it 14 days later; nobody replayed it. No document
seems to have been lost, because the crawls of 5 and 7 December covered the same dates
between them. Checked on 25 December: EUR-Lex lists 41 documents dated 26 November to
6 December, and 39 are in the bucket. The other two only entered its catalogue on 21
and 23 December.

**Detected by.** Chance, on 25 December. The warnings were there and were not acted on.
Two alarms went off that morning (queue age at 06:11, dead-letter queue at 07:09), and
SNS counted both emails as delivered, which does not show that anyone read them. On
11 December the [Live run](https://github.com/zahidhasancode/regwatch/actions/runs/48896571093)
on `main` failed its `dlq` and `alarms` checks for the same reason.

**Cause.** Unknown. The logs were kept for 14 days, as long as the message, so both were
gone before anyone looked. What the metrics still show: the attempts ran for 204, 126 and
7 seconds, so none reached the 300-second timeout, and the first attempts on 5 and
7 December also failed, though their retries worked. An error on a single document is
counted and skipped, so this was something that stopped the whole crawl.

Why it stayed hidden is known:

- The handler reported the failure to SQS but returned normally, so Lambda counted
  no errors.
- The alarm on Lambda errors needed three in an hour. Retries are 30 minutes apart, so
  a daily crawl could never have set it off.
- An alarm sends an email when it changes state, not while it stays on. The dead-letter
  queue got one email in 14 days.

**Fix.** A failed crawl is now a Lambda error, and one error is enough to set off the
alarm.

**Follow-up.** While a message waits in the dead-letter queue, a second alarm sends an
email every morning. Logs are kept for 30 days, so they outlast the message. Tests cover
all three (`tests/test_lambda_crawler.py`, `tests/test_infra_alarms.py`), and the runbook
says what to do when each email arrives.
