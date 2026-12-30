"""Cost accounting for the paid calls. Core CI job: boto3 only, fake clients."""

from __future__ import annotations

import json

import pytest

from regwatch.retrieval.metering import (
    BudgetExceeded,
    MeteredBedrockRuntime,
    MeteredRerankClient,
    model_from_arn,
)
from regwatch.telemetry import MemorySink, Recorder, StepKind, UnknownModelError, cost_usd
from regwatch.telemetry.pricing import SEARCH_UNIT_PRICES, rerank_cost_usd
from retrieval_fakes import FakeBedrockRuntime, FakeRerankAPI

TITAN = "amazon.titan-embed-text-v2:0"
RERANK_ARN = "arn:aws:bedrock:eu-central-1::foundation-model/amazon.rerank-v1:0"


@pytest.fixture(autouse=True)
def _isolated(offline):
    pass


def embed(client, text="Creosote shall not be placed on the market"):
    body = json.dumps({"inputText": text, "dimensions": 256, "normalize": True})
    return client.invoke_model(body=body, modelId=TITAN, accept="application/json")


def rerank(client, n_docs: int):
    sources = [
        {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": "x"}}}
        for _ in range(n_docs)
    ]
    config = {
        "type": "BEDROCK_RERANKING_MODEL",
        "bedrockRerankingConfiguration": {
            "numberOfResults": 1,
            "modelConfiguration": {"modelArn": RERANK_ARN},
        },
    }
    query = [{"type": "TEXT", "textQuery": {"text": "x"}}]
    return client.rerank(queries=query, sources=sources, rerankingConfiguration=config)


def test_titan_is_priced_at_the_eu_south_2_rate():
    # $0.000021 per 1K tokens, AWS Pricing API, 2026-12-05.
    assert cost_usd(TITAN, tokens_in=1_000_000) == pytest.approx(0.021)


def test_rerank_is_priced_per_search_unit_and_unknown_models_refuse():
    assert rerank_cost_usd("amazon.rerank-v1:0", 3) == pytest.approx(0.003)
    assert SEARCH_UNIT_PRICES["cohere.rerank-v3-5:0"] == pytest.approx(0.002)
    with pytest.raises(UnknownModelError):
        rerank_cost_usd("some.rerank-v9", 1)


def test_embedding_tokens_are_counted_from_titans_own_report():
    client = MeteredBedrockRuntime(FakeBedrockRuntime())
    response = embed(client, "one two three four")
    # The body is read for the count and handed back readable.
    assert json.loads(response["body"].read())["embedding"]
    assert client.meter.calls == 1
    assert client.meter.tokens == 4
    assert client.meter.cost_usd == pytest.approx(cost_usd(TITAN, tokens_in=4))


def test_inside_a_run_an_embedding_is_a_priced_retrieval_step():
    sink = MemorySink()
    rec = Recorder(sink)
    client = MeteredBedrockRuntime(FakeBedrockRuntime())
    with rec.run("doc-1"):
        embed(client, "one two three")
    step = sink.runs[0].steps[0]
    assert step.name == "retrieve:embed"
    assert step.kind == StepKind.RETRIEVAL
    assert step.model == TITAN
    assert step.tokens_in == 3
    assert sink.runs[0].cost_usd == pytest.approx(cost_usd(TITAN, tokens_in=3))


def test_outside_a_run_nothing_is_recorded_but_the_meter_still_counts():
    client = MeteredBedrockRuntime(FakeBedrockRuntime())
    embed(client)
    assert client.meter.calls == 1


def test_a_failed_call_is_not_charged():
    client = MeteredBedrockRuntime(FakeBedrockRuntime(fail=ConnectionError("down")))
    with pytest.raises(ConnectionError):
        embed(client)
    assert client.meter.calls == 0
    assert client.meter.cost_usd == 0


def test_a_budget_stops_calls_once_it_is_spent():
    fake = FakeBedrockRuntime()
    one_call = cost_usd(TITAN, tokens_in=4)
    client = MeteredBedrockRuntime(fake, budget_usd=2.5 * one_call)
    for _ in range(3):
        embed(client, "one two three four")
    with pytest.raises(BudgetExceeded, match="after 3 calls"):
        embed(client, "one two three four")
    assert len(fake.requests) == 3, "the refused call never reached Bedrock"
    assert client.meter.cost_usd < 2.5 * one_call + one_call


@pytest.mark.parametrize(("docs", "units"), [(1, 1), (20, 1), (100, 1), (101, 2), (250, 3)])
def test_rerank_search_units_are_one_per_started_hundred_documents(docs, units):
    client = MeteredRerankClient(FakeRerankAPI())
    rerank(client, docs)
    assert client.meter.search_units == units
    assert client.meter.cost_usd == pytest.approx(units * 0.001)


def test_inside_a_run_a_rerank_is_charged_to_its_step():
    sink = MemorySink()
    rec = Recorder(sink)
    client = MeteredRerankClient(FakeRerankAPI())
    with rec.run("doc-1"):
        rerank(client, 20)
    step = sink.runs[0].steps[0]
    assert step.name == "retrieve:rerank"
    assert step.model == "amazon.rerank-v1:0"
    assert step.cost_usd == pytest.approx(0.001)
    assert step.meta == {"search_units": 1, "documents": 20}


def test_model_id_is_read_from_the_arn():
    assert model_from_arn(RERANK_ARN) == "amazon.rerank-v1:0"


def test_charge_adds_a_per_request_cost_to_a_step():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t"), rec.step("x", StepKind.TOOL) as st:
        st.charge(0.25, units=1)
        st.charge(0.5)
    step = sink.runs[0].steps[0]
    assert step.cost_usd == pytest.approx(0.75)
    assert step.meta == {"units": 1}
