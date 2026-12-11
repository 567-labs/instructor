from enum import Enum

import pytest
from pydantic import BaseModel


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class SentimentAnalysis(BaseModel):
    sentiment: Sentiment


test_data = [
    ("I absolutely love this product! It has exceeded all my expectations.", Sentiment.POSITIVE),
    ("The service was terrible. I will never use this company again.", Sentiment.NEGATIVE),
    ("The movie was okay. It had some good moments but overall it was average.", Sentiment.NEUTRAL),
]


@pytest.mark.parametrize("text,expected", test_data)
async def test_sentiment(writer, text, expected):
    result = await writer(SentimentAnalysis, text, system="Classify sentiment as positive, neutral or negative.")
    assert result.sentiment is expected
