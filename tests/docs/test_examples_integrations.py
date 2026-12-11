import pytest
from pytest_examples import CodeExample, EvalExample

from tests.docs._examples import check_example, collect_examples


@pytest.mark.parametrize("example", collect_examples("examples", "integrations"), ids=str)
def test_examples_integrations(example: CodeExample, eval_example: EvalExample):
    check_example(example, eval_example)
