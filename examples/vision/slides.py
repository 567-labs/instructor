"""Group competitors by industry and trace each one to its source slides."""

import sys
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationInfo, field_validator

import instructor


class Competitor(BaseModel):
    name: str
    features: list[str]
    slides: list[int] = Field(
        min_length=1, description="One-based source slide numbers"
    )

    @field_validator("slides")
    @classmethod
    def check_references(cls, slides: list[int], info: ValidationInfo) -> list[int]:
        if not info.context or not all(1 <= i <= info.context["count"] for i in slides):
            raise ValueError("Refer only to slides in the supplied deck")
        return slides


class Industry(BaseModel):
    name: str
    competitor_list: list[Competitor]


class Competition(BaseModel):
    industry_list: list[Industry]


def read_images(image_urls: list[str]) -> Competition:
    if not image_urls:
        raise ValueError("Supply at least one slide")
    prompt = "Extract competitors and their stated features by industry. Number the slides from 1."
    content = [
        {"type": "text", "text": prompt},
        *({"type": "image_url", "image_url": {"url": url}} for url in image_urls),
    ]
    with OpenAI() as sdk:
        return instructor.from_openai(sdk, model="gpt-6-luna").create(
            Competition,
            [{"role": "user", "content": content}],
            context={"count": len(image_urls)},
        )


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "image-file.txt")
    urls = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(read_images(urls).model_dump_json(indent=2))
