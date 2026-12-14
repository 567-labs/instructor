"""Stream Claude batches from the stable or beta endpoint."""

from __future__ import annotations

import json
from typing import Any, BinaryIO

from instructor import _optional as sdk
from instructor.v2.core.protocols import Payload

from ..models import BatchJobInfo
from .base import Source, _SDKProvider, _source


def _api(client: sdk.anthropic.Anthropic):
    try:
        return client.messages.batches
    except AttributeError:
        return client.beta.messages.batches


class AnthropicProvider(_SDKProvider["sdk.anthropic.Anthropic"]):
    _name = "Anthropic"
    _newline = b"\n"

    def _client(self) -> sdk.anthropic.Anthropic:
        return sdk.anthropic.Anthropic()

    def submit_batch(self, file_path_or_buffer: Source, metadata: Payload | None = None, **kwargs: Any) -> str:
        del kwargs
        if metadata:
            print(f"Note: Anthropic batches don't support metadata. Ignoring: {metadata}")
        with self._session("submit") as client, _source(file_path_or_buffer) as source:
            rows = [json.loads(line) for line in source if line.strip()]
            return _api(client).create(requests=rows).id

    def get_status(self, batch_id: str) -> Payload:
        with self._session("get") as client:
            batch = _api(client).retrieve(batch_id)
            return dict(
                id=batch.id,
                status=batch.processing_status,
                created_at=batch.created_at,
                request_counts=getattr(batch, "request_counts", {}),
            )

    def _write(self, client: sdk.anthropic.Anthropic, batch_id: str, output: BinaryIO) -> None:
        api = _api(client)
        status = api.retrieve(batch_id).processing_status
        if status in ("failed", "cancelled", "expired"):
            raise Exception(f"Batch job failed with status: {status}")
        if status != "ended":
            raise Exception(f"Batch not completed, status: {status}")
        for result in api.results(batch_id):
            output.write(result.model_dump_json().encode() + self._newline)

    def cancel_batch(self, batch_id: str) -> Payload:
        with self._session("cancel") as client:
            return _api(client).cancel(batch_id).model_dump()

    def delete_batch(self, batch_id: str) -> Payload:
        with self._session("delete") as client:
            batch = _api(client).retrieve(batch_id)
            return dict(
                id=batch.id, status=batch.processing_status, message="Anthropic does not support batch deletion"
            )

    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]:
        with self._session("list") as client:
            batches = _api(client).list(limit=limit)
            return [BatchJobInfo.from_anthropic(batch.model_dump()) for batch in batches.data]
