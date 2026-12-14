"""Normalized job metadata and typed JSONL results."""

from __future__ import annotations

from contextlib import suppress
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, Literal, TypeAlias, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

from instructor.v2.core.protocols import Payload

T = TypeVar("T", bound=BaseModel)
_Provider = Literal["openai", "anthropic", "mistral"]


class BatchSuccess(BaseModel, Generic[T]):
    """Successful batch result with custom_id"""

    custom_id: str
    result: T
    success: Literal[True] = True

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def usage(self) -> Payload | None:
        """Provider counters outside the result's schema, serialization and equality."""
        return self.__dict__.get("_usage")


class BatchError(BaseModel):
    """Error information for failed batch requests"""

    custom_id: str
    error_type: str
    error_message: str
    success: Literal[False] = False
    raw_data: Payload | None = None


class BatchStatus(str, Enum):
    """Normalized batch status across providers.

    CANCELLED includes cancellation requests still in progress. Use
    BatchJobInfo.raw_status for the provider's exact state.
    """

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class BatchTimestamps(BaseModel):
    """Comprehensive timestamp tracking"""

    created_at: datetime | None = None
    started_at: datetime | None = None  # in_progress_at, processing start
    completed_at: datetime | None = None  # completed_at, ended_at
    failed_at: datetime | None = None
    cancelled_at: datetime | None = None
    expired_at: datetime | None = None
    expires_at: datetime | None = None


class BatchRequestCounts(BaseModel):
    """Unified request counts across providers"""

    total: int | None = None
    completed: int | None = None
    failed: int | None = None
    processing: int | None = None
    succeeded: int | None = None
    errored: int | None = None
    cancelled: int | None = None
    expired: int | None = None


class BatchErrorInfo(BaseModel):
    """Batch-level error information"""

    error_type: str | None = None
    error_message: str | None = None
    error_code: str | None = None


class BatchFiles(BaseModel):
    """File references for batch job"""

    input_file_id: str | None = None
    output_file_id: str | None = None
    error_file_id: str | None = None
    results_url: str | None = None  # Anthropic


class BatchJobInfo(BaseModel):
    """Provider-neutral job metadata. The original response is available in raw_data."""

    id: str
    provider: str
    status: BatchStatus
    raw_status: str  # Original provider status
    timestamps: BatchTimestamps
    request_counts: BatchRequestCounts
    files: BatchFiles
    error: BatchErrorInfo | None = None
    metadata: Payload = Field(default_factory=dict)
    raw_data: Payload | None = None
    model: str | None = None
    endpoint: str | None = None
    completion_window: str | None = None

    @classmethod
    def from_openai(cls, batch_data: Payload) -> Self:
        times = _select(batch_data, *BatchTimestamps.model_fields, started_at="in_progress_at")
        error = None
        if errors := batch_data.get("errors"):
            detail = (errors.get("data") or [errors])[0]
            error = {f"error_{key}": detail.get(key) for key in ("type", "code", "message")}
        counts = _select(batch_data.get("request_counts") or {}, "total", "completed", "failed")
        files = _select(batch_data, "input_file_id", "output_file_id", "error_file_id")
        fields = dict(
            id=batch_data["id"], files=files, error=error, completion_window=batch_data.get("completion_window")
        )
        return cls._job(batch_data, "openai", batch_data["status"], times, counts, fields)

    @classmethod
    def from_anthropic(cls, batch_data: Payload) -> Self:
        source = batch_data.get("request_counts") or {}
        counts = _select(source, "processing", "succeeded", "errored", "expired", cancelled="canceled")
        counts["total"] = sum(filter(None, counts.values()))
        times = _select(
            batch_data, "created_at", "expires_at", completed_at="ended_at", cancelled_at="cancel_initiated_at"
        )
        times["started_at"] = times["created_at"]
        fields = dict(id=batch_data["id"], files=_select(batch_data, "results_url"))
        return cls._job(batch_data, "anthropic", batch_data["processing_status"], times, counts, fields)

    @classmethod
    def from_mistral(cls, batch_data: Payload) -> Self:
        times = _select(batch_data, "created_at", "started_at", "completed_at")
        counts = {k: batch_data.get(k + "_requests") for k in ("total", "completed", "succeeded", "failed")}
        files = _select(batch_data, output_file_id="output_file", error_file_id="error_file")
        files["input_file_id"] = (batch_data.get("input_files") or [None])[0]
        error = None
        if (errors := batch_data.get("errors")) and isinstance(errors[0], dict):
            error = {"error_type": "mistral_error", "error_message": errors[0].get("message")}
        fields = dict(id=batch_data["id"], files=files, error=error, model=batch_data.get("model"))
        return cls._job(batch_data, "mistral", batch_data.get("status", "QUEUED"), times, counts, fields)

    @classmethod
    def _job(
        cls, data: Payload, provider: _Provider, raw: str, times: Payload, counts: Payload, fields: Payload
    ) -> Self:
        fields.update(provider=provider, raw_data=data, request_counts=counts, raw_status=raw)
        if provider != "anthropic":
            fields.update(endpoint=data.get("endpoint"), metadata=data.get("metadata") or {})
        fields["status"] = _STATUSES[provider].get(raw, BatchStatus.PENDING)
        fields["timestamps"] = _timestamps(times, epoch=provider != "anthropic")
        return cls.model_validate(fields)


# Keep the runtime typing.Union object used by older clients.
BatchResult: TypeAlias = Union[BatchSuccess[Any], BatchError]  # noqa: UP007
_COMMON = {
    "failed": BatchStatus.FAILED,
    "cancelled": BatchStatus.CANCELLED,
    "expired": BatchStatus.EXPIRED,
    "in_progress": BatchStatus.PROCESSING,
}
_STATUSES = {
    "openai": {
        **_COMMON,
        "finalizing": BatchStatus.PROCESSING,
        "completed": BatchStatus.COMPLETED,
        "cancelling": BatchStatus.CANCELLED,
    },
    "anthropic": {**_COMMON, "canceling": BatchStatus.CANCELLED, "ended": BatchStatus.COMPLETED},
    "mistral": {
        "RUNNING": BatchStatus.PROCESSING,
        "SUCCESS": BatchStatus.COMPLETED,
        "FAILED": BatchStatus.FAILED,
        "TIMEOUT_EXCEEDED": BatchStatus.EXPIRED,
        "CANCELLATION_REQUESTED": BatchStatus.CANCELLED,
        "CANCELLED": BatchStatus.CANCELLED,
    },
}


def _select(data: Payload, *keys: str, **aliases: str) -> Payload:
    return {key: data.get(aliases.get(key, key)) for key in (*keys, *aliases)}


def _timestamps(values: Payload, *, epoch: bool = True) -> dict[str, datetime]:
    """Accept ISO dates and SDK datetimes. Only OpenAI and Mistral use epoch seconds."""
    parsed = {}
    for key, value in values.items():
        with suppress(OSError, OverflowError, ValueError):
            if isinstance(value, datetime):
                parsed[key] = value
            elif isinstance(value, str):
                parsed[key] = datetime.fromisoformat(value.replace("Z", "+00:00"))
            elif epoch and type(value) in (int, float):
                parsed[key] = datetime.fromtimestamp(value, tz=timezone.utc)
    return parsed
