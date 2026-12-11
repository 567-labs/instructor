from pydantic import BaseModel, Field, field_validator

from tests._models import turn


class UserWithValidation(BaseModel):
    name: str = Field(description="User's full name")
    age: int = Field(description="User's age in years", ge=0, le=150)

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Name cannot be empty")
        return v


class Email(BaseModel):
    email: str = Field(description="Valid email address")

    @field_validator("email")
    @classmethod
    def email_must_be_valid(cls, v: str) -> str:
        if "@" not in v or "." not in v:
            raise ValueError("Must be a valid email address")
        return v


class TemperatureReading(BaseModel):
    celsius: float = Field(description="Temperature in Celsius", ge=-273.15)
    location: str


async def test_basic_validation(core_client):
    user = await core_client.create(UserWithValidation, turn("John Doe is 30 years old"), max_retries=2)
    assert isinstance(user, UserWithValidation) and (user.name, user.age) == ("John Doe", 30)


async def test_list_with_validation(core_client):
    users = await core_client.create(list[UserWithValidation], turn("Extract: Alice is 25, Bob is 30, Carol is 35"))
    assert isinstance(users, list) and all(isinstance(user, UserWithValidation) for user in users)
    assert sorted((u.name, u.age) for u in users) == [("Alice", 25), ("Bob", 30), ("Carol", 35)]


async def test_custom_validator(core_client):
    email = await core_client.create(Email, turn("My email is john@example.com"))
    assert isinstance(email, Email) and email.email == "john@example.com"


async def test_field_constraints(core_client):
    reading = await core_client.create(TemperatureReading, turn("The temperature in Paris is 20 degrees Celsius"))
    assert isinstance(reading, TemperatureReading) and (reading.location, reading.celsius) == ("Paris", 20)
