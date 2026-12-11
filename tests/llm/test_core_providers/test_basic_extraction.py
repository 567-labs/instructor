"""Exercise validation and retry options on the same calls as extraction."""

import pytest
from pydantic import BaseModel, Field, field_validator

from instructor.models import _EXAMPLES
from tests._models import turn
from tests.coverage._streams import resolve
from tests.llm.shared_config import model_for


class User(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(ge=0, le=120)

    @field_validator("name")
    @classmethod
    def normalize(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("Missing name")
        return name.strip().upper()


class Address(BaseModel):
    street: str
    city: str
    country: str


class Contact(User):
    address: Address
    email: str

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str) -> str:
        if "@" not in value or "." not in value:
            raise ValueError("Invalid email")
        return value


class Product(BaseModel):
    name: str = Field(description="Name of the product")
    price: float = Field(description="Price in USD", ge=0)
    in_stock: bool = Field(description="Whether the product is in stock")


@pytest.mark.llm(contract="factory")
@pytest.mark.parametrize("provider", [p for p in (*_EXAMPLES, "vertexai") if p != "bedrock"])
async def test_simple_extraction(make_client, provider, asynchronous):
    client = await make_client(model_for(provider), async_client=asynchronous)
    assert client.create == client.chat.completions.create == client.messages.create
    result = client.messages.create(User, turn("Extract: Jason is 25 years old"), max_retries=2)
    user = await resolve(result, asynchronous)
    assert isinstance(user, User) and (user.name, user.age) == ("JASON", 25)


async def test_list_extraction(core_client):
    result = await core_client.chat.completions.create(
        list[User], turn("Extract: Alice is 30, Bob is 25, Charlie is 35"), max_retries=3
    )
    assert isinstance(result, list) and all(isinstance(user, User) for user in result)
    assert sorted((user.name, user.age) for user in result) == [("ALICE", 30), ("BOB", 25), ("CHARLIE", 35)]


async def test_nested_model_extraction(core_client):
    text = "Extract: John Doe, 28, john@example.com, lives at 123 Main St, Springfield, USA."
    user = await core_client.create(Contact, turn(text))
    assert isinstance(user, Contact) and (user.name, user.age, user.email) == ("JOHN DOE", 28, "john@example.com")
    assert isinstance(user.address, Address)
    assert (user.address.street, user.address.city, user.address.country) == ("123 Main St", "Springfield", "USA")


async def test_extraction_with_field_descriptions(core_client):
    product = await core_client.create(Product, turn("iPhone 15 Pro costs $999 and is currently available"))
    assert isinstance(product, Product) and "iphone" in product.name.lower()
    assert product.price == 999.0 and product.in_stock is True
