"""OpenAI batch files, including partial results and delayed error files."""

from __future__ import annotations

import io
import time
from collections.abc import Iterable
from typing import Any, BinaryIO

from instructor import _optional as sdk
from instructor.v2.core.protocols import Payload

from ..models import BatchJobInfo
from .base import Source, _SDKProvider, _source

_FINISHED = {"completed", "expired", "cancelled"}


def _result_ids(batch: sdk.openai.types.Batch) -> tuple[str, ...] | None:
    """None means wait. A cancelled or expired job may finish with no files."""
    output, error = batch.output_file_id, batch.error_file_id
    files = tuple(dict.fromkeys(filter(None, (output, error))))
    if (counts := batch.request_counts) is None:
        return files or None
    required = ((counts.completed, output), (counts.failed, error))
    if any(count and not ref for count, ref in required):
        return None
    return files if files or batch.status in {"cancelled", "expired"} else None


def _wait_for_files(client: sdk.openai.OpenAI, batch_id: str) -> tuple[str, ...]:
    for attempt, wait in enumerate(range(5, 15), 1):
        print(f"Result files not ready, waiting {wait}s (attempt {attempt}/10)...")
        time.sleep(wait)
        batch = client.batches.retrieve(batch_id)
        if batch.status not in _FINISHED:
            raise Exception(f"Batch status changed to {batch.status} while waiting for result files")
        if (files := _result_ids(batch)) is not None:
            print("Result files now available")
            return files
    raise RuntimeError(
        f"No result files available after 10 retries over 95 seconds. Batch status: {batch.status}, Request counts: {batch.request_counts}."
    )


def _copy_file(chunks: Iterable[bytes], output: BinaryIO, *, trim: bool) -> None:
    """Preserve single files. Trim only the trailing line feeds of joined files."""
    if not trim:
        return output.writelines(chunks)
    end = output.tell()
    for chunk in chunks:
        if length := len(chunk.rstrip(b"\n")):
            end = output.tell() + length
        output.write(chunk)
    output.seek(end)
    output.truncate()


def _download(client: sdk.openai.OpenAI, ref: str, output: BinaryIO, *, trim: bool = False) -> None:
    streaming = getattr(client.files, "with_streaming_response", None)
    if streaming is None:
        response = client.files.content(ref)
        content = getattr(response, "content", None)
        _copy_file([content if isinstance(content, bytes) else response.text.encode()], output, trim=trim)
    else:
        with streaming.content(ref) as result:
            _copy_file(result.iter_bytes(chunk_size=65536), output, trim=trim)


class OpenAIProvider(_SDKProvider["sdk.openai.OpenAI"]):
    _name = "OpenAI"

    def _client(self) -> sdk.openai.OpenAI:
        return sdk.openai.OpenAI()

    def submit_batch(self, file_path_or_buffer: Source, metadata: Payload | None = None, **kwargs: Any) -> str:
        if not isinstance(file_path_or_buffer, (str, io.BytesIO)):
            raise ValueError(f"Unsupported file_path_or_buffer type: {type(file_path_or_buffer)}")
        with self._session("submit") as client, _source(file_path_or_buffer) as source:
            file = ("batch.jsonl", source) if isinstance(file_path_or_buffer, io.BytesIO) else source
            upload = client.files.create(file=file, purpose="batch")
            kwargs.setdefault("endpoint", "/v1/chat/completions")
            kwargs.setdefault("completion_window", "24h")
            return client.batches.create(
                input_file_id=upload.id,
                **kwargs,
                metadata=metadata if metadata is not None else {"description": "Instructor batch job"},
            ).id

    def get_status(self, batch_id: str) -> Payload:
        with self._session("get") as client:
            batch = client.batches.retrieve(batch_id)
            counts = {key: getattr(batch.request_counts, key, 0) for key in ("total", "completed", "failed")}
            return dict(id=batch.id, status=batch.status, created_at=batch.created_at, request_counts=counts)

    def _write(self, client: sdk.openai.OpenAI, batch_id: str, output: BinaryIO) -> None:
        batch = client.batches.retrieve(batch_id)
        if batch.status not in _FINISHED:
            raise Exception(f"Batch not completed, status: {batch.status}")
        if (files := _result_ids(batch)) is None:
            files = _wait_for_files(client, batch_id)
        for index, ref in enumerate(files):
            if index:
                output.write(b"\n")
            _download(client, ref, output, trim=len(files) > 1)

    def cancel_batch(self, batch_id: str) -> Payload:
        with self._session("cancel") as client:
            return client.batches.cancel(batch_id).model_dump()

    def delete_batch(self, batch_id: str) -> Payload:
        with self._session("delete") as client:
            batch = client.batches.retrieve(batch_id)
            return dict(id=batch.id, status=batch.status, message="OpenAI does not support batch deletion")

    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]:
        with self._session("list") as client:
            return [BatchJobInfo.from_openai(job.model_dump()) for job in client.batches.list(limit=limit).data]
