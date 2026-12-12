"""Common expectations for the in-memory and on-disk batch APIs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel

from instructor.batch import BatchJob
from instructor.batch.providers import BatchProvider


def read(provider: BatchProvider, folder: Path, download: bool, batch_id: str = "batch_123") -> str:
    if not download:
        return provider.retrieve_results(batch_id)
    path = folder / "results.jsonl"
    assert provider.download_results(batch_id, str(path)) is None
    return path.read_bytes().decode()


def parse_legacy(content: str, model: type[BaseModel]) -> tuple[list[BaseModel], list[dict[str, Any]]]:
    parsed = BatchJob.parse_from_string(content, model)
    with TemporaryDirectory() as folder:
        path = Path(folder, "batch.jsonl")
        path.write_bytes(content.encode())
        assert BatchJob.parse_from_file(str(path), model) == parsed
    return parsed


class Person(BaseModel):
    name: str
    age: int


def chat(**message: Any) -> dict[str, Any]:
    return {"response": {"body": {"choices": [{"message": message}]}}}


def blocks(*items: dict[str, Any]) -> dict[str, Any]:
    return {"result": {"message": {"content": list(items)}}}
