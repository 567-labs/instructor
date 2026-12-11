import pytest
from pytest_examples import CodeExample, EvalExample

from tests.docs._examples import check_example, collect_examples


@pytest.mark.parametrize("example", collect_examples("examples", "multimodal"), ids=str)
def test_examples_multimodal(example: CodeExample, eval_example: EvalExample):
    check_example(example, eval_example)
