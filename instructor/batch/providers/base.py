"""Base provider class for batch processing."""

from __future__ import annotations

import io
import stat
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO, Generic, Literal, TypeVar, cast

from instructor._optional import _managed as _managed
from instructor.v2.core.protocols import Payload

from ..models import BatchJobInfo

Source = str | io.BytesIO
_Client = TypeVar("_Client")
_Action = Literal["submit", "get", "cancel", "delete", "retrieve", "download", "list"]
_RESOURCE = {"retrieve": "results", "download": "results", "list": "batches", "get": "batch status"}


def _source(value: Source, *, append: bool = False) -> AbstractContextManager[BinaryIO]:
    if isinstance(value, str):
        return open(value, "ab" if append else "rb")
    if isinstance(value, io.BytesIO):
        value.seek(0, io.SEEK_END if append else io.SEEK_SET)
        return nullcontext(value)
    raise ValueError(f"Unsupported file_path_or_buffer type: {type(value)}")


@contextmanager
def _atomic_result_file(destination: str, *, preserve_mode: bool = False) -> Generator[BinaryIO]:
    """Replace a result file only after the provider and output have both closed."""
    handle = NamedTemporaryFile(mode="wb", dir=Path(destination).parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            yield cast(BinaryIO, handle)
        if preserve_mode:
            with suppress(FileNotFoundError):
                mode = Path(destination).lstat().st_mode
                if stat.S_ISREG(mode):
                    temporary.chmod(mode & 0o777)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class BatchProvider(ABC):
    """Common interface for local and remote batch backends."""

    @abstractmethod
    def submit_batch(self, file_path_or_buffer: Source, metadata: Payload | None = None, **kwargs: Any) -> str: ...

    @abstractmethod
    def get_status(self, batch_id: str) -> Payload: ...

    @abstractmethod
    def retrieve_results(self, batch_id: str) -> str: ...

    @abstractmethod
    def download_results(self, batch_id: str, file_path: str) -> None: ...

    @abstractmethod
    def cancel_batch(self, batch_id: str) -> Payload: ...

    @abstractmethod
    def delete_batch(self, batch_id: str) -> Payload: ...

    @abstractmethod
    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]: ...


class _SDKProvider(BatchProvider, Generic[_Client]):
    """Keep an owned client alive through the last record, including error paths."""

    _name: str
    _newline = b""

    @abstractmethod
    def _client(self) -> _Client: ...

    @abstractmethod
    def _write(self, client: _Client, batch_id: str, output: BinaryIO) -> None: ...

    @contextmanager
    def _session(self, action: _Action) -> Generator[_Client]:
        try:
            client = self._client()
            with _managed(client):
                yield client
        except Exception as exc:
            if action == "submit" and isinstance(exc, (TypeError, ValueError)):
                raise
            if isinstance(exc, NotImplementedError) and action == "delete":
                raise
            kind = RuntimeError if action == "submit" or self._name == "Mistral" else Exception
            resource = _RESOURCE.get(action, "batch")
            raise kind(f"Failed to {action} {self._name} {resource}: {exc}") from exc

    def retrieve_results(self, batch_id: str) -> str:
        with self._session("retrieve") as client, io.BytesIO() as output:
            self._write(client, batch_id, output)
            return output.getvalue().removesuffix(self._newline).decode()

    def download_results(self, batch_id: str, file_path: str) -> None:
        # Commit after the SDK session closes successfully.
        with _atomic_result_file(file_path) as output, self._session("download") as client:
            self._write(client, batch_id, output)
