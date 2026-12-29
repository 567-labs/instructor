from collections.abc import Sequence
from typing import Annotated

from pydantic import BaseModel

from instructor import Partial


class Inner(BaseModel):
    name: str
    value: int = 0


class Outer(BaseModel):
    annotated_inner: Annotated[Inner, "meta"]
    annotated_items: list[Annotated[Inner, "meta"]]
    sequence_items: Sequence[Inner]
    annotated_sequence: Annotated[Sequence[Inner], "meta"]


def test_partial_builds_nested_models_in_annotated_and_sequence_fields() -> None:
    partial = Partial[Outer].model_validate(
        {
            "annotated_inner": {"name": "a"},
            "annotated_items": [{"name": "b", "value": 2}],
            "sequence_items": [{"name": "c"}],
            "annotated_sequence": [{"name": "d", "value": 4}],
        }
    )

    assert isinstance(partial.annotated_inner, Inner)
    assert partial.annotated_inner.name == "a"
    assert isinstance(partial.annotated_items[0], Inner)
    assert partial.annotated_items[0].value == 2
    assert isinstance(partial.sequence_items[0], Inner)
    assert partial.sequence_items[0].name == "c"
    assert isinstance(partial.annotated_sequence[0], Inner)
    assert partial.annotated_sequence[0].value == 4
