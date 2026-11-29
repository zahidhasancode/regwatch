# Infrastructure

Terraform for the AWS side. Validated but **not yet applied** — see the warning
below before running anything that costs money.

## Before you deploy: which account?

`var.aws_profile` has **no default**, deliberately. A stray `terraform apply`
must not land in whichever account happens to be configured on the machine.

Create a personal account and profile first:

```bash
aws configure --profile regwatch-personal
aws sts get-caller-identity --profile regwatch-personal   # check the account id
```

## What gets created

| Resource | Why | Rough cost |
|---|---|---|
| S3 bucket, versioned, IA after 30 days | Raw documents: fetch once, keep forever | cents |
| SQS queue + dead-letter queue | A regulator's 500 must not lose a document | free tier |
| SSM SecureString parameter | API key. Parameter Store is free; Secrets Manager is ~$0.40/secret/month | free |
| EventBridge schedule | Hourly crawl | free |
| IAM role, least privilege | Scoped to this project's own ARNs | free |
| CloudWatch log groups, 14-day retention | Retention set explicitly — unset means forever, and forever costs | cents |
| AWS Budget, 50% actual + 100% forecast | Fires *before* the money is spent | free |
| SNS topic + 2 alarms | DLQ not empty; queue older than 30 minutes | free tier |

No database yet. Postgres is the one genuinely expensive piece (~€12–15/month
even at `t4g.micro`), and there is nothing to keep in it until approvals and
subscribers exist. The raw store is S3 and the search index is rebuilt in
process. Adding it later is a change to this file, not a migration.

Expected run cost is **a few euros a month plus model tokens**, which is why
the budget is set at $40 rather than something that would mask a runaway.

## Deploying

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars   # set YOUR profile and email
terraform init
terraform plan                                  # read this properly
terraform apply
```

Then write the real API key, which Terraform never sees:

```bash
aws ssm put-parameter --profile <your-profile> \
  --name "$(terraform output -raw api_key_parameter)" \
  --type SecureString --value "sk-ant-..." --overwrite
```

And confirm the SNS subscription email, or no alarm will reach you.

```bash
terraform output env_file >> ../.env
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
