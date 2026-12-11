import pytest
from pytest_examples import CodeExample, EvalExample

from tests.docs._examples import check_example, collect_examples


@pytest.mark.parametrize("example", collect_examples("concepts", "operations"), ids=str)
def test_format_concepts_operations(example: CodeExample, eval_example: EvalExample):
    check_example(example, eval_example)
