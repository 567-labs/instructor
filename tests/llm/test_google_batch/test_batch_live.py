"""Live round trip through the Google batch provider.

Batch jobs take several minutes, so this test only runs when
INSTRUCTOR_RUN_BATCH_LIVE_TESTS=1. ``genai.Client()`` picks the backend from
the environment; Vertex AI also needs INSTRUCTOR_BATCH_GCS_URI.
"""

from __future__ import annotations

import os
import time

import pytest
from pydantic import BaseModel

from instructor.batch import BatchProcessor, BatchSuccess

if os.getenv("INSTRUCTOR_RUN_BATCH_LIVE_TESTS") != "1":
    pytest.skip(
        "Set INSTRUCTOR_RUN_BATCH_LIVE_TESTS=1 to run live batch jobs",
        allow_module_level=True,
    )
pytest.importorskip("google.genai")

pytestmark = pytest.mark.llm

MODEL = os.getenv("INSTRUCTOR_GOOGLE_BATCH_MODEL", "gemini-3.5-flash-lite")
FINISHED = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


class Track(BaseModel):
    title: str
    composer: str | None = None


class Page(BaseModel):
    tracks: list[Track]
    ids: dict[str, str]


def test_google_batch_round_trip() -> None:
    processor: BatchProcessor[Page] = BatchProcessor(f"google/{MODEL}", Page)
    text = (
        "Cue sheet: 1. 'Morning Light' by Ana Ruiz (ISWC T-123). "
        "2. 'Night Drive', unknown composer (ISWC T-456)."
    )
    buffer = processor.create_batch_from_messages(
        [
            [
                {
                    "role": "system",
                    "content": "Extract the tracks. ids maps title to ISWC.",
                },
                {"role": "user", "content": text},
            ],
            [{"role": "user", "content": text}],
        ],
        file_path=None,
        custom_ids=["page 1", "page-2"],
    )

    batch_id = processor.submit_batch(buffer)
    deadline = time.monotonic() + 60 * 60
    status = processor.get_batch_status(batch_id)
    while status["status"] not in FINISHED:
        assert time.monotonic() < deadline, f"Batch {batch_id} did not finish"
        time.sleep(30)
        status = processor.get_batch_status(batch_id)

    assert status["status"] == "JOB_STATE_SUCCEEDED", status
    results = {r.custom_id: r for r in processor.retrieve_results(batch_id)}
    assert set(results) == {"page 1", "page-2"}
    for result in results.values():
        assert isinstance(result, BatchSuccess), result
        assert {track.title for track in result.result.tracks} == {
            "Morning Light",
            "Night Drive",
        }

    jobs = processor.list_batches(limit=20)
    assert batch_id in {job.id for job in jobs}
