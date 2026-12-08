"""
Google batch processing implementation.

This module contains the Google batch provider. It uses the ``google-genai``
SDK and works with both backends that SDK supports:

- Gemini Developer API: the input file is uploaded through the Files API.
- Vertex AI (also called the Gemini platform): the input and output live in
  Cloud Storage, so the provider needs a ``gs://`` location to write to.

``genai.Client()`` picks the backend from the environment. The provider does
not read those variables itself; it checks the backend on the built client.
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from itertools import islice
from typing import Any

from ..models import BatchJobInfo
from .base import BatchProvider, _atomic_result_file

logger = logging.getLogger(__name__)

GCS_URI_ENV = "INSTRUCTOR_BATCH_GCS_URI"

_COMPLETED_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/some/prefix`` into ``("bucket", "some/prefix")``"""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, got {uri!r}")
    bucket, _, prefix = uri[len("gs://") :].partition("/")
    if not bucket:
        raise ValueError(f"Cloud Storage URI has no bucket: {uri!r}")
    return bucket, prefix


def _read_input(file_path_or_buffer: str | io.BytesIO) -> bytes:
    if isinstance(file_path_or_buffer, str):
        with open(file_path_or_buffer, "rb") as f:
            return f.read()
    if isinstance(file_path_or_buffer, io.BytesIO):
        return file_path_or_buffer.getvalue()
    raise ValueError(
        f"Unsupported file_path_or_buffer type: {type(file_path_or_buffer)}"
    )


class GoogleProvider(BatchProvider):
    """Google batch provider for the Gemini Developer API and Vertex AI"""

    def __init__(self, client: Any = None, storage_client: Any = None) -> None:
        """
        Args:
            client: Optional ``google.genai.Client``. Defaults to ``genai.Client()``,
                which picks the backend from environment variables.
            storage_client: Optional ``google.cloud.storage.Client`` used for
                Vertex AI input and output. Built from the genai client's
                project and credentials when omitted.
        """
        self._injected_client = client
        self._injected_storage_client = storage_client

    def _client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        try:
            from google import genai
        except ImportError as e:
            raise RuntimeError(
                "Google batch jobs require the google-genai package. "
                'Install it with pip install "instructor[google-genai]"'
            ) from e
        return genai.Client()

    def _storage_client(self, client: Any) -> Any:
        if self._injected_storage_client is not None:
            return self._injected_storage_client
        try:
            from google.cloud import storage
        except ImportError as e:
            raise RuntimeError(
                "Google batch jobs on Vertex AI require the google-cloud-storage "
                'package. Install it with pip install "instructor[vertexai]"'
            ) from e
        api_client = getattr(client, "_api_client", None)
        return storage.Client(
            project=getattr(api_client, "project", None),
            credentials=getattr(api_client, "_credentials", None),
        )

    def _upload_to_gcs(
        self, client: Any, content: bytes, gcs_uri: str | None
    ) -> tuple[str, str]:
        """Upload the input under a fresh folder; return (src, dest) URIs"""
        gcs_uri = gcs_uri or os.getenv(GCS_URI_ENV)
        if not gcs_uri:
            raise ValueError(
                "Google batch jobs on Vertex AI need a Cloud Storage location. "
                f"Pass gcs_uri='gs://bucket/prefix' or set {GCS_URI_ENV}."
            )
        folder = f"{gcs_uri.rstrip('/')}/{uuid.uuid4().hex}"
        bucket_name, prefix = _split_gcs_uri(folder)
        blob = (
            self._storage_client(client)
            .bucket(bucket_name)
            .blob(f"{prefix}/input.jsonl")
        )
        blob.upload_from_string(content, content_type="application/jsonl")
        return f"{folder}/input.jsonl", f"{folder}/output/"

    def submit_batch(
        self,
        file_path_or_buffer: str | io.BytesIO,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        """Submit a Google batch job and return its resource name

        Args:
            file_path_or_buffer: Request lines written with provider="google"
            metadata: ``description`` becomes the job's display name. Google
                batch jobs have no metadata field, so other keys are dropped.
            **kwargs: ``model`` (required), ``display_name``, and ``gcs_uri``
                (Vertex AI only; defaults to ``INSTRUCTOR_BATCH_GCS_URI``)
        """
        model = kwargs.get("model")
        if not model:
            raise ValueError("Google batch jobs require a model")

        metadata = metadata or {}
        display_name = (
            kwargs.get("display_name")
            or metadata.get("description")
            or "instructor-batch"
        )
        if dropped := sorted(set(metadata) - {"description"}):
            logger.debug("Google batch jobs have no metadata; ignoring %s", dropped)

        client = self._client()
        content = _read_input(file_path_or_buffer)
        try:
            from google.genai import types

            if getattr(client, "vertexai", False):
                src, dest = self._upload_to_gcs(client, content, kwargs.get("gcs_uri"))
                config = types.CreateBatchJobConfig(
                    display_name=display_name, dest=dest
                )
            else:
                uploaded = client.files.upload(
                    file=io.BytesIO(content),
                    config=types.UploadFileConfig(
                        mime_type="jsonl", display_name=display_name
                    ),
                )
                src = uploaded.name
                config = types.CreateBatchJobConfig(display_name=display_name)

            job = client.batches.create(model=model, src=src, config=config)
            logger.info(f"Successfully submitted batch job: {job.name}")
            return job.name
        except (ValueError, TypeError) as e:
            logger.error(
                "Validation error in Google batch submission (%s)", type(e).__name__
            )
            raise
        except Exception as e:
            logger.error("Failed to submit Google batch (%s)", type(e).__name__)
            raise RuntimeError(f"Failed to submit Google batch: {e}") from e

    def get_status(self, batch_id: str) -> dict[str, Any]:
        """Get Google batch status. ``status`` is the plain state name."""
        client = self._client()
        try:
            job = client.batches.get(name=batch_id)
        except Exception as e:
            raise RuntimeError(f"Failed to get Google batch status: {e}") from e

        info = BatchJobInfo.from_google(job.model_dump(mode="json"))
        counts = info.request_counts
        return {
            "id": info.id,
            "status": info.raw_status,
            "created_at": info.timestamps.created_at,
            "request_counts": {
                "total": counts.total,
                "succeeded": counts.succeeded,
                "failed": counts.failed,
            },
        }

    def _completed_job(self, client: Any, batch_id: str) -> Any:
        """Fetch a batch job, verifying it produced downloadable results"""
        job = client.batches.get(name=batch_id)
        # str(JobState.X) gives "JobState.X"; the value is the plain name
        state = job.state.value if job.state else "JOB_STATE_UNSPECIFIED"
        if state not in _COMPLETED_STATES:
            message = f"Batch not completed, status: {state}"
            error_message = getattr(job.error, "message", None)
            if error_message:
                message += f" ({error_message})"
            raise RuntimeError(message)
        if job.dest is None or not (job.dest.file_name or job.dest.gcs_uri):
            raise RuntimeError("Batch has no output location available")
        return job

    def _read_output(self, client: Any, job: Any) -> bytes:
        if job.dest.file_name:
            data = client.files.download(file=job.dest.file_name)
            if data is None:
                raise RuntimeError(f"Empty download for {job.dest.file_name}")
            return data

        # Vertex AI writes results to <dest>/prediction-model-<time>/*.jsonl
        output_info = getattr(job, "output_info", None)
        output_dir = (
            getattr(output_info, "gcs_output_directory", None) or job.dest.gcs_uri
        )
        bucket_name, prefix = _split_gcs_uri(output_dir.rstrip("/") + "/")
        blobs = sorted(
            (
                blob
                for blob in self._storage_client(client).list_blobs(
                    bucket_name, prefix=prefix
                )
                if blob.name.endswith(".jsonl")
            ),
            key=lambda blob: blob.name,
        )
        if not blobs:
            raise RuntimeError(f"No result files found under {output_dir}")
        return b"".join(
            blob.download_as_bytes().rstrip(b"\n") + b"\n" for blob in blobs
        )

    def retrieve_results(self, batch_id: str) -> str:
        """Retrieve Google batch results as JSONL text"""
        client = self._client()
        try:
            job = self._completed_job(client, batch_id)
            return self._read_output(client, job).decode("utf-8")
        except Exception as e:
            raise RuntimeError(f"Failed to retrieve Google results: {e}") from e

    def download_results(self, batch_id: str, file_path: str) -> None:
        """Download Google batch results to a file"""
        client = self._client()
        try:
            job = self._completed_job(client, batch_id)
            data = self._read_output(client, job)
            with _atomic_result_file(file_path) as output:
                output.write(data)
        except Exception as e:
            raise RuntimeError(f"Failed to download Google results: {e}") from e

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        """Cancel a Google batch job and return its updated state"""
        client = self._client()
        try:
            client.batches.cancel(name=batch_id)
            return client.batches.get(name=batch_id).model_dump(mode="json")
        except Exception as e:
            raise RuntimeError(f"Failed to cancel Google batch: {e}") from e

    def delete_batch(self, batch_id: str) -> dict[str, Any]:
        """Delete a Google batch job"""
        client = self._client()
        try:
            return client.batches.delete(name=batch_id).model_dump(mode="json")
        except Exception as e:
            raise RuntimeError(f"Failed to delete Google batch: {e}") from e

    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]:
        """List Google batch jobs"""
        client = self._client()
        try:
            jobs = client.batches.list(config={"page_size": limit})
            return [
                BatchJobInfo.from_google(job.model_dump(mode="json"))
                for job in islice(jobs, limit)
            ]
        except Exception as e:
            raise RuntimeError(f"Failed to list Google batches: {e}") from e
