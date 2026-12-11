"""Batch jobs through either supported Mistral SDK layout."""

from __future__ import annotations

import os
from typing import Any, BinaryIO

from instructor.v2.core.protocols import Payload
from instructor.v2.providers._mistral_sdk import load_mistral_client_type as _load_mistral_client_type

from ..models import BatchJobInfo
from .base import Source, _managed, _SDKProvider, _source


def _to_dict(obj: Any) -> Payload:
    return obj if isinstance(obj, dict) else obj.model_dump()


class MistralProvider(_SDKProvider[Any]):
    _name = "Mistral"

    def _client(self) -> Any:
        client_type = _load_mistral_client_type()
        if client_type is None:
            raise RuntimeError(
                'Mistral batch jobs require the mistralai package. Install it with pip install "instructor[mistral]"'
            )

        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY environment variable is not set")

        return client_type(api_key=api_key)

    def _write(self, client: Any, batch_id: str, output: BinaryIO) -> None:
        job = client.batch.jobs.get(job_id=batch_id)

        if job.status != "SUCCESS":
            raise RuntimeError(f"Batch not completed, status: {job.status}")

        succeeded = getattr(job, "succeeded_requests", 0) or 0
        failed = getattr(job, "failed_requests", 0) or 0
        if failed and not succeeded:
            total = getattr(job, "total_requests", succeeded + failed)
            raise RuntimeError(f"All {total} batch requests failed. No results will be available.")

        if not job.output_file:
            raise RuntimeError("Batch has no output file ID available")

        result = client.files.download(file_id=job.output_file)
        with _managed(result):
            if hasattr(result, "iter_bytes"):
                output.writelines(result.iter_bytes(chunk_size=65536))
            else:
                output.write(result.read())

    def submit_batch(self, file_path_or_buffer: Source, metadata: Payload | None = None, **kwargs: Any) -> str:
        if not (model := kwargs.get("model")):
            raise ValueError("Mistral batch jobs require a model")
        with self._session("submit") as client, _source(file_path_or_buffer) as source:
            upload = client.files.upload(file={"file_name": "batch.jsonl", "content": source}, purpose="batch")
            return client.batch.jobs.create(
                input_files=[upload.id],
                model=model,
                endpoint=kwargs.get("endpoint", "/v1/chat/completions"),
                metadata=metadata or {},
            ).id

    def get_status(self, batch_id: str) -> Payload:
        with self._session("get") as client:
            job = client.batch.jobs.get(job_id=batch_id)
            counts = {key: getattr(job, f"{key}_requests", None) for key in ("total", "succeeded", "failed")}
            return dict(id=job.id, status=job.status, created_at=job.created_at, request_counts=counts)

    def cancel_batch(self, batch_id: str) -> Payload:
        with self._session("cancel") as client:
            return _to_dict(client.batch.jobs.cancel(job_id=batch_id))

    def delete_batch(self, batch_id: str) -> Payload:
        with self._session("delete") as client:
            delete = getattr(client.batch.jobs, "delete", None)
            if delete is None:
                raise NotImplementedError(
                    "Deleting batch jobs requires mistralai>=2.0.0; the installed SDK has no delete endpoint"
                )
            return _to_dict(delete(job_id=batch_id))

    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]:
        with self._session("list") as client:
            jobs = getattr(client.batch.jobs.list(page_size=limit), "data", None) or []
            return [BatchJobInfo.from_mistral(_to_dict(job)) for job in jobs[:limit]]
