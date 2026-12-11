"""Prepare requests locally. Running this example never submits a job."""

import argparse
import sys
from contextlib import redirect_stdout
from io import BytesIO

from pydantic import BaseModel

from instructor import BatchProcessor


class User(BaseModel):
    name: str
    age: int


def prepare(model: str) -> BytesIO:
    processor = BatchProcessor(model, User)
    return processor.create_batch_from_messages(
        [
            [{"role": "user", "content": "Mina is 32 years old."}],
            [{"role": "user", "content": "Omar is 29 years old."}],
        ],
        custom_ids=["mina", "omar"],
        temperature=None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    model = parser.parse_args().model
    with redirect_stdout(sys.stderr):
        requests = prepare(model)
    print(requests.getvalue().decode(), end="")
