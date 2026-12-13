"""OpenAI batch files, including partial results and delayed error files."""

from __future__ import annotations

import io
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, BinaryIO

from instructor.v2.core.protocols import Payload

from ..models import BatchJobInfo
from .base import Source, _SDKProvider, _source

if TYPE_CHECKING:
    from openai import OpenAI
    from openai.types import Batch


def _result_ids(batch: Batch) -> tuple[str, ...] | None:
    """None means wait. A cancelled or expired job may finish with no files."""
    output, error = batch.output_file_id, batch.error_file_id
    counts = batch.request_counts
    if counts is not None and ((counts.completed and not output) or (counts.failed and not error)):
        return None
    if output or error:
        return tuple(dict.fromkeys(ref for ref in (output, error) if ref))
    return () if counts is not None and batch.status in {"cancelled", "expired"} else None


def _wait_for_files(client: OpenAI, batch_id: str) -> tuple[str, ...]:
    for attempt in range(11):
        if attempt:
            wait = 4 + attempt
            print(f"Result files not ready, waiting {wait}s (attempt {attempt}/10)...")
            time.sleep(wait)
        batch = client.batches.retrieve(batch_id)
        if batch.status not in {"completed", "expired", "cancelled"}:
            raise Exception(
                f"Batch status changed to {batch.status} while waiting for result files"
                if attempt
                else f"Batch not completed, status: {batch.status}"
            )
        if (files := _result_ids(batch)) is None:
            continue
        if attempt:
            print("Result files now available")
        return files
    raise RuntimeError(
        f"No result files available after 10 retries over 95 seconds. Batch status: {batch.status}, Request counts: {batch.request_counts}."
    )


def _copy_file(chunks: Iterable[bytes], output: BinaryIO, *, trim: bool) -> None:
    """Preserve single files. Trim only the trailing line feeds of joined files."""
    end = output.tell()
    for chunk in chunks:
        if trim and (length := len(chunk.rstrip(b"\n"))):
            end = output.tell() + length
        output.write(chunk)
    if trim:
        output.seek(end)
        output.truncate()


def _download(client: OpenAI, ref: str, output: BinaryIO, *, trim: bool = False) -> None:
    streaming = getattr(client.files, "with_streaming_response", None)
    if streaming is None:
        response = client.files.content(ref)
        content = getattr(response, "content", None)
        _copy_file([content if isinstance(content, bytes) else response.text.encode()], output, trim=trim)
    else:
        with streaming.content(ref) as result:
            _copy_file(result.iter_bytes(chunk_size=65536), output, trim=trim)


class OpenAIProvider(_SDKProvider["OpenAI"]):
    _name = "OpenAI"

    def _client(self) -> OpenAI:
        from openai import OpenAI

        return OpenAI()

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

    def _write(self, client: OpenAI, batch_id: str, output: BinaryIO) -> None:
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
