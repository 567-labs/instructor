"""Provider-neutral response schemas whose validation makes lost context observable."""

from pydantic import BaseModel, ValidationInfo, field_validator


class Answer(BaseModel):
    answer: float

    @field_validator("answer")
    @classmethod
    def scale(cls, value: float, info: ValidationInfo) -> float:
        return value * (info.context or {}).get("scale", 1)


class Address(BaseModel):
    city: str


class Person(BaseModel):
    address: Address
    age: int | None = None


class Value(BaseModel):
    value: int


class User(BaseModel):
    name: str
