import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

from tests.docs._examples import check_example


@pytest.mark.parametrize("example", list(find_examples("docs/blog/posts")), ids=str)
def test_index(example: CodeExample, eval_example: EvalExample):
    check_example(example, eval_example)
