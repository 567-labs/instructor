import pytest
from pytest_examples import CodeExample, EvalExample

from tests.docs._examples import check_example, collect_examples


@pytest.mark.parametrize("example", collect_examples("examples", "providers"), ids=str)
def test_examples_providers(example: CodeExample, eval_example: EvalExample):
    check_example(example, eval_example)
