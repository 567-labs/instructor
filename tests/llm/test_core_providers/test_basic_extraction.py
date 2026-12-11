from pydantic import BaseModel, Field

from tests._models import User, turn


class Address(BaseModel):
    street: str
    city: str
    country: str


class UserWithAddress(BaseModel):
    name: str
    age: int
    address: Address


class Product(BaseModel):
    name: str = Field(description="Name of the product")
    price: float = Field(description="Price in USD")
    in_stock: bool = Field(description="Whether the product is in stock")


async def test_simple_extraction(core_client):
    user = await core_client.messages.create(User, turn("Extract: Jason is 25 years old"))
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 25)


async def test_list_extraction(core_client):
    result = await core_client.chat.completions.create(
        list[User], turn("Extract: Alice is 30, Bob is 25, Charlie is 35")
    )
    assert isinstance(result, list) and all(isinstance(user, User) for user in result)
    assert sorted((user.name, user.age) for user in result) == [("Alice", 30), ("Bob", 25), ("Charlie", 35)]


async def test_nested_model_extraction(core_client):
    text = "Extract: John Doe, 28 years old, lives at 123 Main St, Springfield, USA"
    user = await core_client.create(UserWithAddress, turn(text))
    assert isinstance(user, UserWithAddress) and (user.name, user.age) == ("John Doe", 28)
    assert isinstance(user.address, Address)
    assert (user.address.street, user.address.city, user.address.country) == ("123 Main St", "Springfield", "USA")


async def test_extraction_with_field_descriptions(core_client):
    product = await core_client.create(Product, turn("iPhone 15 Pro costs $999 and is currently available"))
    assert isinstance(product, Product) and "iphone" in product.name.lower()
    assert product.price == 999.0 and product.in_stock is True
