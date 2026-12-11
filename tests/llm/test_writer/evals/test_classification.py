"""Exercise enum responses with the sync SDK and literal responses with the async SDK."""

from enum import Enum
from typing import Literal

import pytest
from pydantic import BaseModel


class Spam(str, Enum):
    SPAM = "spam"
    NOT_SPAM = "not_spam"


class Topic(str, Enum):
    BILLING = "billing"
    GENERAL_QUERY = "general_query"
    HARDWARE = "hardware"


class SpamPrediction(BaseModel):
    class_label: Spam


class LiteralSpam(BaseModel):
    class_label: Literal["spam", "not_spam"]


class Ticket(BaseModel):
    predicted_labels: list[Topic]


class LiteralTicket(BaseModel):
    predicted_labels: list[Literal["billing", "general_query", "hardware"]]


@pytest.mark.parametrize("text,expected", [("I am a spammer", "spam"), ("I am not a spammer", "not_spam")])
async def test_classification(writer, asynchronous, text, expected):
    schema = LiteralSpam if asynchronous else SpamPrediction
    result = await writer(schema, f"Classify the following text: {text}", asynchronous=asynchronous)
    assert isinstance(result.class_label, str if asynchronous else Spam)
    assert result.class_label == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I am having trouble with my billing", ["billing"]),
        ("I am having trouble with my hardware", ["hardware"]),
        ("I have a general query and a billing issue", ["general_query", "billing"]),
    ],
)
async def test_ticket_topics(writer, asynchronous, text, expected):
    schema = LiteralTicket if asynchronous else Ticket
    result = await writer(schema, f"List only the topics in this support ticket: {text}", asynchronous=asynchronous)
    assert all(isinstance(topic, str if asynchronous else Topic) for topic in result.predicted_labels)
    assert sorted(result.predicted_labels) == sorted(expected)
