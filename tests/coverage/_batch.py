"""Common expectations for the in-memory and on-disk batch APIs."""

from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel

from instructor.batch.providers import BatchProvider


def read(provider: BatchProvider, folder: Path, download: bool, batch_id: str = "batch_123") -> str:
    if not download:
        return provider.retrieve_results(batch_id)
    path = folder / "results.jsonl"
    assert provider.download_results(batch_id, str(path)) is None
    return path.read_bytes().decode()


class UploadOptions(TypedDict, total=False):
    metadata: dict[str, str]
    endpoint: str
    completion_window: str


class Person(BaseModel):
    name: str
    age: int


def chat(**message: Any) -> dict[str, Any]:
    return {"response": {"body": {"choices": [{"message": message}]}}}


def blocks(*items: dict[str, Any]) -> dict[str, Any]:
    return {"result": {"message": {"content": list(items)}}}
