"""Verify the opt-in Decisions API and both raw answer formats."""

from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field

import instructor
from instructor.decisions import Noul, Score
from tests.coverage._streams import resolve
from tests.llm.shared_config import DECISIONS, METERED, ORDERED_ANSWERS, model_for

LEVELS = ["Not urgent", "Somewhat urgent", "Emergency"]
STATE = {"ticket": "Please refund the duplicate charge on my invoice. There is no rush."}


class TicketDecision(BaseModel):
    department: Literal["billing", "technical"] = Field(description="Which team handles the customer's request?")
    refund: Annotated[float, Noul("Is the customer requesting a refund?")]
    urgency: Annotated[float, Score("How urgently does the customer need help?", LEVELS, scale=(0, 10))]


def assert_distribution(answer: dict[str, Any], keys: set[str], ordered: bool) -> None:
    probabilities = answer["probabilities"]
    if ordered:
        assert isinstance(probabilities, list) and len(probabilities) == len(keys)
        probabilities = {str(item["value"]): item["probability"] for item in probabilities}
    assert set(probabilities) == keys
    for value in (*probabilities.values(), answer["confidence"]):
        assert type(value) in (float, int) and 0 <= value <= 1
    assert sum(probabilities.values()) == pytest.approx(1, abs=1e-5)


def assert_live_contract(provider: str, result: TicketDecision, raw: dict[str, Any]) -> None:
    assert isinstance(result, TicketDecision)
    assert result.department == "billing" and 0.5 < result.refund <= 1 and 0 <= result.urgency <= 10
    assert isinstance(raw["model"], str) and raw["model"]
    answers = raw["answers"]
    ordered = provider in ORDERED_ANSWERS
    if ordered:
        assert isinstance(answers, list) and [answer["name"] for answer in answers] == list(TicketDecision.model_fields)
        answers = {answer["name"]: answer for answer in answers}
    else:
        assert set(answers["urgency"]["legend"]) == {"0", "1", "2"}
    assert answers["department"]["type"] == "choice" and answers["department"]["choice"] == result.department
    kind, key = ("predicate", "probability") if ordered else ("noul", "noul")
    assert answers["refund"]["type"] == kind and answers["refund"][key] == result.refund
    assert answers["urgency"]["type"] == "score" and result.urgency == pytest.approx(answers["urgency"]["score"] * 5)
    assert_distribution(answers["department"], {"billing", "technical"}, ordered)
    assert_distribution(answers["urgency"], {"0", "1", "2"}, ordered)
    usage = raw["usage"]
    assert type(usage["input_tokens"]) is int and usage["input_tokens"] > 0
    assert type(usage["output_tokens"]) is int
    assert usage["output_tokens"] == 0 if ordered else usage["output_tokens"] > 0
    if provider in METERED:
        assert type(usage["cost"]) in (int, float) and 0 <= usage["cost"] < float("inf")


@pytest.mark.llm(contract="decisions")
@pytest.mark.parametrize("provider", DECISIONS)
async def test_live_decisions_contract(provider, asynchronous, own_sdk):
    model = model_for(provider, decisions=True)
    client = await own_sdk(instructor.from_provider(model, mode=instructor.Mode.DECISIONS, async_client=asynchronous))
    answer = client.create_with_completion(response_model=TicketDecision, context=STATE)
    assert_live_contract(provider, *await resolve(answer, asynchronous))
