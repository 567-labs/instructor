"""Translate arithmetic into a bounded sequence of operations."""

from fractions import Fraction
from typing import Annotated, Literal

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

import instructor

Number = Annotated[int, Field(ge=-1_000_000, le=1_000_000, strict=True)]


class Step(BaseModel, frozen=True, extra="forbid"):
    op: Literal["add", "subtract", "multiply", "divide"]
    value: Number

    @model_validator(mode="after")
    def check_divisor(self) -> Self:
        if self.op == "divide" and self.value == 0:
            raise ValueError("The divisor must be nonzero")
        return self


class Calculation(BaseModel, frozen=True, extra="forbid"):
    start: Number
    steps: tuple[Step, ...] = Field(max_length=16)

    def evaluate(self) -> Fraction:
        value = Fraction(self.start)
        for step in self.steps:
            match step.op:
                case "add":
                    value += step.value
                case "subtract":
                    value -= step.value
                case "multiply":
                    value *= step.value
                case "divide":
                    value /= step.value
        return value


def translate(question: str) -> Calculation:
    with OpenAI() as sdk:
        return instructor.from_openai(sdk).create(
            model="gpt-6-luna",
            response_model=Calculation,
            messages=[
                {
                    "role": "system",
                    "content": "Choose a starting integer and arithmetic steps to apply in order.",
                },
                {"role": "user", "content": question},
            ],
        )


if __name__ == "__main__":
    calculation = translate(
        "An item sold for 360 at a 20% markup on cost. What did it cost?"
    )
    print(calculation.model_dump_json(indent=2))
    print(calculation.evaluate())
