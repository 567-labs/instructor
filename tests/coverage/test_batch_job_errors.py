"""OpenAI batch-level errors retain their SDK error details."""

from hypothesis import given, strategies as st

from instructor.batch.models import BatchErrorInfo, BatchJobInfo, BatchStatus
from tests.coverage._openai import batch


@given(
    st.lists(st.tuples(st.text(), st.text()), max_size=10),
    st.none() | st.integers(0, 500),
    st.none() | st.dictionaries(st.text(), st.text(), max_size=3),
)
def test_sdk_job_preserves_errors_and_nullable_fields(details, total, metadata):
    """2482a16a. A list of file validation errors is distinct from an absent error."""
    rows = [dict(code=code, message=text, line=i, param="messages") for i, (code, text) in enumerate(details, 1)]
    counts = None if total is None else dict(total=total, completed=total // 2, failed=0)
    payload = batch(
        "failed", request_counts=counts, metadata=metadata, errors={"object": "list", "data": rows}
    ).model_dump()
    job = BatchJobInfo.from_openai(payload)
    assert job.status is BatchStatus.FAILED and job.raw_data == payload
    assert job.metadata == (metadata or {})
    assert job.request_counts.model_dump(exclude_none=True) == (counts or {})
    assert payload["errors"]["data"] == rows
    code, text = details[0] if details else (None, None)
    assert job.error == BatchErrorInfo(error_code=code, error_message=text)


def test_absent_null_and_flat_errors():
    payload = batch("failed", counts=(1, 0, 1), metadata={}, errors=None).model_dump()
    assert BatchJobInfo.from_openai(payload).error is None
    del payload["errors"]
    assert BatchJobInfo.from_openai(payload).error is None
    detail = dict(type="validation", code="invalid", message="Bad file")
    expected = BatchErrorInfo(error_type="validation", error_code="invalid", error_message="Bad file")
    for errors in (detail, {"data": [detail, {}]}):
        assert BatchJobInfo.from_openai(dict(payload, errors=errors)).error == expected
