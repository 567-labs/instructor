"""Generate a program for review. No generated path is opened or executed."""

from openai import OpenAI
from pydantic import BaseModel

from instructor import from_openai


class File(BaseModel):
    file_name: str
    body: str


class Program(BaseModel):
    files: list[File]


def develop(data: str) -> Program:
    with OpenAI() as sdk:
        client = from_openai(sdk, model="gpt-6-luna")
        return client.create(
            response_model=Program,
            messages=[{"role": "user", "content": data}],
        )


if __name__ == "__main__":
    program = develop("Create a FastAPI app with one addition endpoint and a README.")
    print(program.model_dump_json(indent=2))
