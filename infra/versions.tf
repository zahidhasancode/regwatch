terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # State stays local until there is a second person or a CI deploy. A remote
  # backend with locking is the right answer then, not before — an S3 backend
  # for a one-person project is cost and ceremony for no benefit.
  #
  # backend "s3" {
  #   bucket       = "regwatch-tfstate"
  #   key          = "regwatch/terraform.tfstate"
  #   region       = "eu-south-2"
  #   use_lockfile = true
  # }
}

provider "aws" {
  region  = var.region
  profile = var.aws_profile

  default_tags {
    tags = {
      Project     = "regwatch"
      ManagedBy   = "terraform"
      Environment = var.environment
      # Makes every cost in the bill traceable to this project, which is what
      # the cost-per-brief figure is reconciled against.
      CostCentre = "regwatch"
    }
  }
}
