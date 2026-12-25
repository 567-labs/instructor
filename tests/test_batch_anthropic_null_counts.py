from instructor.batch.models import BatchJobInfo


def test_anthropic_batch_with_null_request_counts() -> None:
    result = BatchJobInfo.from_anthropic(
        {
            "id": "batch-null-counts",
            "processing_status": "in_progress",
            "request_counts": None,
        }
    )
    assert result.request_counts.total == 0
    assert result.request_counts.processing is None


def test_anthropic_batch_with_null_count_values() -> None:
    result = BatchJobInfo.from_anthropic(
        {
            "id": "batch-null-values",
            "processing_status": "ended",
            "request_counts": {"processing": None, "succeeded": 2, "errored": None},
        }
    )
    assert result.request_counts.total == 2
    assert result.request_counts.succeeded == 2
