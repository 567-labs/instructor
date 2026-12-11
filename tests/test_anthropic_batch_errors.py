"""Claude's stable and legacy batch error formats carry the same provider details."""

import json

import pytest
from anthropic.types.messages import MessageBatchIndividualResponse as Row
from hypothesis import given, strategies as st

from instructor.batch import BatchError, BatchProcessor, BatchSuccess
from tests.coverage._anthropic import message
from tests.coverage._batch import Person

pytestmark = pytest.mark.unit


@given(st.sampled_from(["invalid_request_error", "rate_limit_error"]), st.text(min_size=1))
def test_sdk_and_legacy_batch_errors_match_in_mixed_files(kind, detail):
    """128cf447. Claude returns 'errored' alongside successful SDK messages."""
    person = Person(name="Ada", age=36)
    msg = message({"type": "text", "text": person.model_dump_json()})
    success = Row.model_validate({"custom_id": "good", "result": {"type": "succeeded", "message": msg}})
    error = {"error": {"type": kind, "message": detail}}
    legacy = {"custom_id": "old", "result": {"type": "error", "error": error}}
    sdk = Row.model_validate({"custom_id": "new", "result": {"type": "errored", "error": {"type": "error", **error}}})
    lines = [success.model_dump_json(), sdk.model_dump_json(), json.dumps(legacy)]
    assert BatchProcessor("anthropic/test", Person).parse_results("\n".join(lines)) == [
        BatchSuccess(custom_id="good", result=person),
        BatchError(custom_id="new", error_type=kind, error_message=detail, raw_data=sdk.model_dump(mode="json")),
        BatchError(custom_id="old", error_type=kind, error_message=detail, raw_data=legacy),
    ]
