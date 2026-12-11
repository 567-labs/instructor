"""Read the example program and print a proposed patch without applying it."""

from pathlib import Path

from generate import Program
from openai import OpenAI
from pydantic import BaseModel

from instructor import from_openai


class Diff(BaseModel):
    """Proposed changes in unified diff format."""

    diff: str


def refactor(new_requirements: str, program: Program) -> Diff:
    with OpenAI() as sdk:
        client = from_openai(sdk, model="gpt-6-luna")
        return client.create(
            response_model=Diff,
            messages=[
                {"role": "user", "content": new_requirements},
                {"role": "user", "content": program.model_dump_json()},
            ],
        )


if __name__ == "__main__":
    sample = Path(__file__).with_name("program.json")
    program = Program.model_validate_json(sample.read_bytes())
    print(refactor("Add an integration test for the example API.", program).diff)
