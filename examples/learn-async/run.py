"""Extract several records concurrently with one client and bounded concurrency."""

import asyncio

from openai import AsyncOpenAI
from pydantic import BaseModel

import instructor


class Person(BaseModel):
    name: str
    age: int


async def extract_people(texts: list[str], limit: int = 2) -> list[Person]:
    if limit < 1:
        raise ValueError("limit must be positive")
    semaphore = asyncio.Semaphore(limit)
    async with AsyncOpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")

        async def extract(text: str) -> Person:
            async with semaphore:
                return await client.create(Person, [{"role": "user", "content": text}])

        tasks = [asyncio.create_task(extract(text)) for text in texts]
        try:
            return await asyncio.gather(*tasks)
        finally:
            # Finish cancellation before closing the shared client.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    print(asyncio.run(extract_people(["Mary is 21", "Joe is 25", "Jill is 26"])))
