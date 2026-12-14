"""Extract a name and age from spoken audio."""

from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from instructor import Audio, from_openai


class Person(BaseModel):
    name: str | None
    age: int | None


def extract(path: Path) -> Person:
    audio = Audio.from_path(path)
    with OpenAI() as sdk:
        return from_openai(sdk, model="gpt-audio-1.5").create(
            response_model=Person,
            modalities=["text"],
            messages=[
                {
                    "role": "user",
                    "content": [
                        "Extract the name and age. Use null for missing details.",
                        audio,
                    ],
                }
            ],
        )


if __name__ == "__main__":
    print(extract(Path(__file__).with_name("output.wav")))
