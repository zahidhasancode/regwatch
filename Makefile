.DEFAULT_GOAL := help
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: help install install-agent install-crewai install-retrieval test lint fmt crawl crawl-boe crawl-s3 discover label label-stats mcp mcp-http agent agent-mock agent-mock-crewai approvals eval eval-ablate eval-retrieval index index-estimate report report-real smoke clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip

install: $(VENV)  ## Create the venv and install the package with dev extras
	$(PIP) install --quiet -e ".[dev]"
	@echo "Installed. Agent extras are separate: make install-agent"

install-agent: $(VENV)  ## Install the agent dependencies (langgraph, anthropic, boto3)
	$(PIP) install --quiet -e ".[agent,dev]"

install-crewai: $(VENV)  ## Add CrewAI, to run the specialist panel as a crew (--crew crewai)
	$(PIP) install --quiet -e ".[agent,crewai,dev]"

install-retrieval: $(VENV)  ## Install the retrieval variants (LlamaIndex, LangChain, Bedrock)
	$(PIP) install --quiet -e ".[retrieval,dev]"

test: $(VENV)  ## Run the test suite (no network, no API keys)
	$(PY) -m pytest

lint: $(VENV)  ## Check formatting and lint
	$(VENV)/bin/ruff check src tests scripts
	$(VENV)/bin/ruff format --check src tests scripts

fmt: $(VENV)  ## Fix formatting
	$(VENV)/bin/ruff format src tests scripts
	$(VENV)/bin/ruff check --fix src tests scripts

crawl: $(VENV)  ## Crawl EUR-Lex into the raw store (last 10 days, 10 documents)
	$(PY) scripts/crawl.py --days 10 --limit 10

discover: $(VENV)  ## List what EUR-Lex published recently, without fetching
	$(PY) scripts/crawl.py --days 10 --discover-only --limit 40

eval: $(VENV)  ## Run the golden set (baseline only)
	$(PY) scripts/run_evals.py

eval-ablate: $(VENV)  ## Run the golden set plus every ablation variant
	$(PY) scripts/run_evals.py --ablate

report: $(VENV)  ## Run everything and write the report JSON to reports/
	$(PY) scripts/run_evals.py --ablate --out reports
	$(PY) scripts/eval_retrieval.py --raw $(RAW) --out reports

eval-retrieval: $(VENV)  ## Each retrieval variant: recall@k and MRR (labelled), latency, cost
	$(PY) scripts/eval_retrieval.py --raw $(RAW) --agent-queries --out reports

index-estimate: $(VENV)  ## What embedding the corpus would cost; makes no call
	$(PY) scripts/build_index.py --raw $(RAW) --dry-run

index: $(VENV)  ## Build the vector index on Bedrock (prints the cost and asks first)
	$(PY) scripts/build_index.py --raw $(RAW)

report-real: $(VENV)  ## Every real-agent variant on the golden set (real cost, capped at 2 USD)
	$(PY) scripts/run_evals.py --agent real --raw $(RAW) --out reports

clean:  ## Remove the venv and caches
	rm -rf $(VENV) .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

# The run to label and the store holding its documents. Override on the
# command line: make label RUN=/path/to/decisions.jsonl RAW=/path/to/raw
PROFILE ?= evals/profiles/lexflow-ai.json
RUN ?= runs/decisions.jsonl
RAW ?= raw

label: $(VENV)  ## Label a real run's documents into the golden set, blind (interactive)
	$(PY) scripts/label.py --profile $(PROFILE) --run $(RUN) --raw $(RAW)

label-stats: $(VENV)  ## Golden set progress
	$(PY) scripts/label.py --profile $(PROFILE) --run $(RUN) --raw $(RAW) --stats

mcp: $(VENV)  ## Run the MCP server over stdio (for Claude Desktop)
	$(PY) -m regwatch.mcp.server --raw raw

mcp-http: $(VENV)  ## Run the MCP server over streamable HTTP on :8765
	$(PY) -m regwatch.mcp.server --raw raw --http --port 8765

crawl-boe: $(VENV)  ## Crawl the BOE (Spanish sources)
	$(PY) scripts/crawl.py --source boe --days 3 --limit 20

crawl-s3: $(VENV)  ## Crawl straight into the S3 bucket named by $REGWATCH_BUCKET
	$(PY) scripts/crawl.py --days 14 --limit 20 --require-s3

agent: $(VENV)  ## Run the agent over crawled documents and file briefs for approval
	$(PY) scripts/run_agent.py --limit 5

agent-mock: $(VENV)  ## Same, with no model call and no cost
	$(PY) scripts/run_agent.py --limit 5 --mock

agent-mock-crewai: $(VENV)  ## Same, with the specialist panel run as a CrewAI crew
	$(PY) scripts/run_agent.py --limit 5 --mock --crew crewai

approvals: $(VENV)  ## Serve the approval queue on http://127.0.0.1:8000
	$(VENV)/bin/uvicorn regwatch.api.app:app --app-dir src --host 127.0.0.1 --port 8000

smoke: $(VENV)  ## Check the deployed stack end to end; run after every terraform apply
	$(PY) scripts/smoke.py --json reports/smoke.json
