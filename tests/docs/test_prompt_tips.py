import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

from tests.docs._examples import format_or_lint


@pytest.mark.parametrize("example", list(find_examples("docs/prompting")), ids=str)
@pytest.mark.skip(reason="Skipping this for now")
def test_format_concepts(example: CodeExample, eval_example: EvalExample):
    format_or_lint(example, eval_example)
