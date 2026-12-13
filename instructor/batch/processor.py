"""Build, submit and parse typed JSONL batches."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable, Iterator, Sequence, Sized
from contextlib import nullcontext
from functools import cached_property
from typing import Any, Generic, overload

from pydantic import JsonValue
from pydantic_core import PydanticUndefined

from instructor._factory import split_model
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.protocols import Payload

from ._results import M, _decode, _extract, _lines, _missing_error, _row_usage
from .models import BatchError, BatchJobInfo, BatchSuccess, T
from .providers import _NAMES, BatchProvider, get_provider
from .providers.base import _atomic_result_file
from .request import _RESPONSES, BatchRequest, _Row, _uses_responses

_ANTHROPIC_CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")


class BatchProcessor(Generic[T]):
    """Write and parse local JSONL, or submit it through a provider SDK."""

    def __init__(self, model: str, response_model: type[T]):
        self.model = model
        self.response_model = response_model
        self.provider_name, self.model_name = split_model(model)
        if self.provider_name not in _NAMES:
            self.provider = get_provider(self.provider_name)

    @cached_property
    def provider(self) -> BatchProvider:
        """Resolve the SDK on the first remote operation."""
        return get_provider(self.provider_name)

    @overload
    def create_batch_from_messages(
        self,
        messages_list: Iterable[list[Payload]],
        file_path: None = None,
        max_tokens: int | None = 1000,
        temperature: float | None = 0.1,
        custom_ids: Sequence[str] | None = None,
        *,
        strict: bool = True,
    ) -> io.BytesIO: ...

    @overload
    def create_batch_from_messages(
        self,
        messages_list: Iterable[list[Payload]],
        file_path: str,
        max_tokens: int | None = 1000,
        temperature: float | None = 0.1,
        custom_ids: Sequence[str] | None = None,
        *,
        strict: bool = True,
    ) -> str: ...

    def create_batch_from_messages(
        self,
        messages_list: Iterable[list[Payload]],
        file_path: str | None = None,
        max_tokens: int | None = 1000,
        temperature: float | None = 0.1,
        custom_ids: Sequence[str] | None = None,
        *,
        strict: bool = True,
    ) -> str | io.BytesIO:
        """Write rows in order. A file becomes visible only after every row succeeds."""
        rows = self._rows(messages_list, custom_ids)
        count = 0
        buffer = io.BytesIO()
        target = nullcontext(buffer) if file_path is None else _atomic_result_file(file_path, preserve_mode=True)
        encode = None
        with target as output:
            for custom_id, messages in rows:
                if encode is None:
                    row: _Row = BatchRequest(
                        custom_id=custom_id,
                        messages=messages,
                        response_model=self.response_model,
                        model=self.model_name,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        strict=strict,
                    )
                    encode = row._encoder(self.provider_name)
                else:
                    row = _Row(custom_id=custom_id, messages=messages)
                output.write(encode(row))
                count += 1
        label, result = ("buffer", buffer) if file_path is None else (f"file {file_path}", file_path)
        print(f"Created batch {label} with {count} requests")
        buffer.seek(0)
        return result

    def _rows(
        self, messages: Iterable[list[Payload]], custom_ids: Sequence[str] | None
    ) -> Iterator[tuple[str, list[Payload]]]:
        """Validate and freeze supplied IDs before consuming a one-pass message source."""
        if custom_ids is None:
            return ((f"request-{i}", row) for i, row in enumerate(messages))
        ids = tuple(custom_ids)
        if isinstance(messages, Sized) and len(ids) != (expected := len(messages)):
            raise ValueError(f"custom_ids has {len(ids)} items but messages_list has {expected}")
        if len(set(ids)) != len(ids):
            raise ValueError("custom_ids must be unique")
        if self.provider_name == "anthropic" and (invalid := [c for c in ids if not _ANTHROPIC_CUSTOM_ID.fullmatch(c)]):
            raise ValueError(f"Anthropic custom_ids must match {_ANTHROPIC_CUSTOM_ID.pattern}: {invalid}")
        return zip(ids, messages, strict=True)

    def submit_batch(
        self, file_path_or_buffer: str | io.BytesIO, metadata: Payload | None = None, **kwargs: Any
    ) -> str:
        """Submit batch job to the provider and return job ID"""
        if metadata is None:
            metadata = {"description": "Instructor batch job"}
        if _uses_responses(self.provider_name, self.model_name):
            kwargs.setdefault("endpoint", _RESPONSES)
        elif self.provider_name == "mistral":
            kwargs.setdefault("model", self.model_name)

        return self.provider.submit_batch(file_path_or_buffer, metadata=metadata, **kwargs)

    def get_batch_status(self, batch_id: str) -> Payload:
        """Get batch job status from the provider"""
        return self.provider.get_status(batch_id)

    def retrieve_results(self, batch_id: str) -> list[BatchSuccess[T] | BatchError]:
        """Retrieve and parse batch results from the provider"""
        return self.parse_results(self.provider.retrieve_results(batch_id))

    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]:
        """List batch jobs for the current provider"""
        return self.provider.list_batches(limit)

    def get_results(self, batch_id: str, file_path: str | None = None) -> list[BatchSuccess[T] | BatchError]:
        """Fetch once. When saving a file, validate exactly the rows written to it."""
        return self.retrieve_results(batch_id) if file_path is None else list(self.iter_results(batch_id, file_path))

    def iter_results(self, batch_id: str, file_path: str) -> Iterator[BatchSuccess[T] | BatchError]:
        """Download once on first iteration, then validate each row of the saved file."""
        self.provider.download_results(batch_id, file_path)
        with open(file_path, encoding="utf-8") as rows:
            yield from map(self._parse_row, _lines(rows))

    def cancel_batch(self, batch_id: str) -> Payload:
        """Cancel a batch job"""
        return self.provider.cancel_batch(batch_id)

    def delete_batch(self, batch_id: str) -> Payload:
        """Delete a batch job (only available for completed batches)"""
        return self.provider.delete_batch(batch_id)

    def parse_results(self, results_content: str) -> list[BatchSuccess[T] | BatchError]:
        """Return one typed result per nonblank JSONL row, in input order."""
        return list(map(self._parse_row, _lines(results_content.split("\n"))))

    def _parse_row(self, line: str) -> BatchSuccess[T] | BatchError:
        try:
            data = _decode(line)
            ref = data.get("custom_id", "unknown")
            if not isinstance(ref, str):
                raise ValueError("Expected a string custom_id")
        except (ValueError, RecursionError, AttributeError) as exc:
            return BatchError(
                custom_id="unknown",
                error_type="json_parse_error",
                error_message=f"Failed to parse JSON: {exc}",
                raw_data={"raw_line": line},
            )

        value = None
        try:
            value = self._extract_from_response(data, missing=PydanticUndefined)
            if value is not PydanticUndefined:
                row = BatchSuccess(custom_id=ref, result=self.response_model.model_validate(value))
                object.__setattr__(row, "_usage", _row_usage(data, self.provider_name))
                return row
            kind, message = _missing_error(self.provider_name, data)
        except IncompleteOutputException as exc:
            kind, message = "incomplete_output", str(exc)
        except Exception as exc:
            kind, message = "parsing_error", f"Failed to parse into {self.response_model.__name__}: {exc}"
        raw = value if isinstance(value, dict) else data
        return BatchError(custom_id=ref, error_type=kind, error_message=message, raw_data=raw)

    def _extract_from_response(self, data: Payload, missing: M | None = None) -> JsonValue | M:
        return _extract(data, self.provider_name, self.response_model.__name__, missing)
