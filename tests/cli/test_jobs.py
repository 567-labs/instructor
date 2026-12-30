"""Tests for instructor.cli.jobs."""

from types import SimpleNamespace
from typing import Any, Optional

import pytest


@pytest.mark.parametrize(
    (
        "n_epochs",
        "batch_size",
        "learning_rate_multiplier",
        "validation_file_id",
        "expected_extra",
    ),
    [
        (None, None, None, None, {}),
        (None, None, None, "", {}),
        (
            3,
            16,
            0.5,
            "file-val-456",
            {
                "hyperparameters": {
                    "n_epochs": 3,
                    "batch_size": 16,
                    "learning_rate_multiplier": 0.5,
                },
                "validation_file": "file-val-456",
            },
        ),
        (2, None, None, None, {"hyperparameters": {"n_epochs": 2}}),
        (None, None, None, "file-val-789", {"validation_file": "file-val-789"}),
    ],
)
def test_create_from_id_optional_params(
    monkeypatch: pytest.MonkeyPatch,
    n_epochs: Optional[int],
    batch_size: Optional[int],
    learning_rate_multiplier: Optional[float],
    validation_file_id: Optional[str],
    expected_extra: dict[str, Any],
) -> None:
    from instructor.cli import jobs

    recorded_calls: list[dict[str, Any]] = []

    def fake_create(**kwargs: Any) -> SimpleNamespace:
        recorded_calls.append(kwargs)
        return SimpleNamespace(id="ftjob-123")

    fake_client = SimpleNamespace(
        fine_tuning=SimpleNamespace(jobs=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(jobs, "client", fake_client)
    monkeypatch.setattr(jobs, "watch", lambda **_kwargs: None)

    jobs.create_from_id(
        id="file-123",
        model="gpt-5.4-mini",
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate_multiplier=learning_rate_multiplier,
        validation_file_id=validation_file_id,
    )

    assert recorded_calls == [
        {
            "training_file": "file-123",
            "model": "gpt-5.4-mini",
            **expected_extra,
        }
    ]
