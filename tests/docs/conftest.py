from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pytest_examples import CodeExample, EvalExample


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("docs")
    group.addoption(
        "--run-doc-examples",
        action="store_true",
        help="Execute doc code examples (requires network access and API keys).",
    )


class _OfflineExamples(EvalExample):
    def run(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    run_print_update = run


@pytest.fixture
def eval_example(tmp_path: Path, request: pytest.FixtureRequest, _examples_to_update: list[CodeExample]):
    updating = request.config.getoption("update_examples", default=False)
    runner = EvalExample if updating or request.config.getoption("run_doc_examples") else _OfflineExamples
    example = runner(tmp_path=tmp_path, pytest_request=request)
    yield example
    if updating:
        _examples_to_update.extend(example.to_update)
