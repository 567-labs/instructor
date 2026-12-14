"""Compare language retention with or without a detected-language field."""

import argparse
import asyncio
from pathlib import Path

from langdetect import detect
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

import instructor


class Summary(BaseModel):
    summary: str


class MultilingualSummary(BaseModel):
    detected_language: str
    summary: str = Field(description="Summarize in the original language.")


async def main(baseline: bool) -> None:
    text = Path(__file__).with_name("documents.txt").read_text(encoding="utf-8")
    passages = text.strip().split("\n---\n")
    async with AsyncOpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        model = Summary if baseline else MultilingualSummary
        for passage in passages:
            before = detect(passage)
            result = await client.create(
                response_model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "Summarize the article in its original language.",
                    },
                    {"role": "user", "content": passage},
                ],
            )
            after = detect(result.summary)
            print(
                before, after, before == after, getattr(result, "detected_language", "")
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", action="store_true", help="Omit the language field"
    )
    asyncio.run(main(parser.parse_args().baseline))
