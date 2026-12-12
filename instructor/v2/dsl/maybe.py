from typing import Generic, TypeVar, cast

from pydantic import BaseModel, Field, create_model

from instructor._types import TypeForm

T = TypeVar("T", bound=BaseModel)


class MaybeBase(BaseModel, Generic[T]):
    """Extract a result from a model, if any, otherwise set the error and message fields."""

    result: T | None
    error: bool = False
    message: str | None

    def __bool__(self) -> bool:
        return self.result is not None


def Maybe(model: type[T]) -> type[MaybeBase[T]]:
    """Legacy result/error envelope. For a nullable result, use `model | None`."""
    optional = cast("TypeForm[T | None]", model | None)
    result = Field(default=None, description="Correctly extracted result from the model, if any, otherwise None")
    message = Field(default=None, description="Error message if no result was found, should be short and concise")
    return create_model(
        f"Maybe{model.__name__}", __base__=MaybeBase, result=(optional, result), message=(str | None, message)
    )
