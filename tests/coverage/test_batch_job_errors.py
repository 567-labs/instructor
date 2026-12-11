"""OpenAI batch-level errors retain their SDK error details."""

from typing import Any

from hypothesis import given, strategies as st
from openai.types import Batch
from openai.types.batch import BatchRequestCounts

from instructor.batch.models import BatchErrorInfo, BatchJobInfo, BatchStatus


def batch_payload(errors: Any) -> dict[str, Any]:
    return Batch(
        id="batch-test",
        completion_window="24h",
        created_at=1720000000,
        endpoint="/v1/chat/completions",
        input_file_id="file-test",
        object="batch",
        status="failed",
        request_counts=BatchRequestCounts(total=1, completed=0, failed=1),
        metadata={},
        errors=errors,
    ).model_dump()


@given(st.lists(st.tuples(st.text(), st.text()), max_size=10))
def test_job_error_exposes_first_sdk_error_and_keeps_every_original(details):
    """2482a16a. A list of file validation errors is distinct from an absent error."""
    rows = [dict(code=code, message=text, line=i, param="messages") for i, (code, text) in enumerate(details, 1)]
    payload = batch_payload({"object": "list", "data": rows})
    job = BatchJobInfo.from_openai(payload)
    assert job.status is BatchStatus.FAILED and job.raw_data == payload
    assert payload["errors"]["data"] == rows
    code, text = details[0] if details else (None, None)
    assert job.error == BatchErrorInfo(error_code=code, error_message=text)


def test_absent_null_and_flat_errors():
    payload = batch_payload(None)
    assert BatchJobInfo.from_openai(payload).error is None
    del payload["errors"]
    assert BatchJobInfo.from_openai(payload).error is None
    payload["errors"] = {"type": "validation", "code": "invalid", "message": "Bad file"}
    assert BatchJobInfo.from_openai(payload).error == BatchErrorInfo(
        error_type="validation", error_code="invalid", error_message="Bad file"
    )
