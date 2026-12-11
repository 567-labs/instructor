"""Extract a rectangular table without guessing the types of its cells."""

import sys
from collections.abc import Iterator

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

import instructor


class Table(BaseModel):
    caption: str
    columns: list[str] = Field(min_length=1)
    rows: list[list[str | None]]

    @model_validator(mode="after")
    def check_width(self) -> Self:
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Every row must have one cell per column")
        return self


def extract_table(url: str) -> Iterator[Table]:
    prompt = "Extract each table separately. Preserve the text of each cell and use null for missing cells."
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        yield from client.create_iterable(
            response_model=Table, messages=[{"role": "user", "content": content}]
        )


if __name__ == "__main__":
    for table in extract_table(sys.argv[1]):
        print(table.model_dump_json())
