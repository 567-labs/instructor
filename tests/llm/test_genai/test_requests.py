"""End-to-end Google calls. Local schema contracts live in tests/v2/test_google_schema.py."""

from decimal import Decimal

import pytest
from pydantic import BaseModel, ValidationError, field_validator

from instructor import Mode
from instructor.core.exceptions import InstructorRetryException
from tests._models import User


class Users(BaseModel):
    users: list[User]


def content(text):
    from google.genai import types

    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


FACT = "Ivan is 28 years old"
TASK = "Make sure that the response is a list of users"
USER = {"role": "user", "content": TASK}


@pytest.mark.parametrize("form", ["bare", "system", "parts", "system_option", "native"])
async def test_prompt_formats(ask, form):
    options = {
        "bare": {"messages": [FACT]},
        "system": {"messages": [{"role": "system", "content": FACT}, USER]},
        "parts": {"messages": [{"role": "system", "content": ["Ivan is", " 28 years old"]}, USER]},
        "system_option": {"messages": [USER], "system": FACT},
        "native": {"messages": [content(TASK)], "system": FACT},
    }
    result = await ask(Users, **options[form])
    assert result.users == [User(name="Ivan", age=28)]


TEMPLATE = "Extract {{name}} is {{age}} years old."


@pytest.mark.parametrize("form", ["native", "text", "parts"])
async def test_template_formats(ask, form):
    values = {"name": "Jason", "age": 25}
    message = (
        content(TEMPLATE)
        if form == "native"
        else {"role": "user", "content": [TEMPLATE] if form == "parts" else TEMPLATE}
    )
    result = await ask(User, messages=[message], context=values)
    assert result.model_dump() == values


async def test_optional_nested_model(ask):
    class Address(BaseModel):
        street: str
        city: str

    class Person(BaseModel):
        name: str
        address: Address | None = None

    result = await ask(Person, "John loves to go gardening with his friends")
    assert result.name == "John" and result.address is None


async def test_1964_union(ask):
    class Customer(BaseModel):
        name: str
        id_value: str | int

    result = await ask(Customer, "User name is Alice with ID 12345")
    assert result.name == "Alice" and result.id_value in ("12345", 12345)


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.TOOLS])
async def test_profile(ask, mode, asynchronous):
    class Profile(User):
        email: str | None = None
        is_premium: bool
        score: float

    prompt = "Create a user profile for John Doe, age 25, premium user with score 85.5 and no email."
    result = await ask(Profile, prompt, mode=mode, asynchronous=asynchronous)
    assert result.model_dump() == dict(name="John Doe", age=25, email=None, is_premium=True, score=85.5)


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.TOOLS])
async def test_employees(ask, mode, asynchronous):
    class Employee(User):
        department: str | None = None

    class Team(BaseModel):
        users: list[Employee]

    prompt = "Create a list of 3 employees: Alice (30, Engineering), Bob (25, Marketing), Charlie (35, no department)"
    result = await ask(Team, prompt, mode=mode, asynchronous=asynchronous)
    assert sorted((u.name, u.age, u.department) for u in result.users) == [
        ("Alice", 30, "Engineering"),
        ("Bob", 25, "Marketing"),
        ("Charlie", 35, None),
    ]


async def test_invoice_decimals(ask, asynchronous):
    class Receipt(BaseModel):
        item: str
        quantity: int
        price: Decimal
        total: Decimal

    class Invoice(BaseModel):
        receipts: list[Receipt]
        grand_total: Decimal

    order = (
        "1 coffee for $4.25 and 1 muffin for $2.75"
        if asynchronous
        else "2 apples for $1.50 each and 3 bananas for $0.75 each"
    )
    result = await ask(Invoice, f"I bought {order}. Calculate the total.", asynchronous=asynchronous)
    assert len(result.receipts) == 2 and isinstance(result.grand_total, Decimal)
    for receipt in result.receipts:
        assert isinstance(receipt.price, Decimal) and isinstance(receipt.total, Decimal)
        assert receipt.total == receipt.price * receipt.quantity
    assert result.grand_total == sum(row.total for row in result.receipts) == Decimal("7" if asynchronous else "5.25")
    if not asynchronous:
        for name, quantity in (("apple", 2), ("banana", 3)):
            assert any(name in r.item.lower() and r.quantity == quantity for r in result.receipts)


async def test_price(ask):
    class Product(BaseModel):
        name: str
        price: Decimal

    result = await ask(Product, "The laptop costs $999.99")
    assert result.name.lower() == "laptop" and result.price == Decimal("999.99")


async def test_validation_retry_preserves_model_content(ask):
    class Impossible(BaseModel):
        value: int

        @field_validator("value")
        @classmethod
        def reject(cls, _value: int) -> int:
            raise ValueError("force retry for reask validation coverage")

    with pytest.raises(InstructorRetryException) as error:
        await ask(Impossible, "Return any integer value", mode=Mode.TOOLS, max_retries=1)
    failure = error.value
    assert failure.failed_attempts and len(failure.failed_attempts) == failure.n_attempts == 2
    for attempt in failure.failed_attempts:
        assert isinstance(attempt.exception, ValidationError) and "force retry" in str(attempt.exception)
    first = failure.failed_attempts[0].completion
    assert first and failure.create_kwargs
    assert first.candidates[0].content in failure.create_kwargs["contents"]


async def test_template_loop(ask):
    people = {"Jason": 25, "Elizabeth": 12, "Chris": 27}
    prompt = "Extract users. {% for name, age in people.items() %}{{ name }} is {{ age }}. {% endfor %}"
    result = await ask(Users, prompt, context={"people": people}, asynchronous=True)
    assert sorted((user.name, user.age) for user in result.users) == sorted(people.items())


async def test_audio(ask, tmp_path):
    import wave

    from instructor import Audio

    class Description(BaseModel):
        summary: str

    # Generate one second of silence. Never send a person's recording.
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        stream.writeframes(bytes(32000))
    result = await ask(Description, ["Describe this audio in one sentence.", Audio.from_path(path)])
    assert result.summary.strip()


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.TOOLS])
@pytest.mark.parametrize("native", [False, True])
async def test_vertex_template(ask, vertex, mode, native):
    from google.genai import types

    values = {"name": "Jason", "age": 25}
    prompt = [types.Part.from_text(text=TEMPLATE)] if native else TEMPLATE
    assert (await ask(User, prompt, context=values, mode=mode, vertex=vertex)).model_dump() == values


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.TOOLS])
async def test_vertex_mixed_parts(ask, vertex, mode):
    from google.genai import types

    class Item(BaseModel):
        name: str
        price: float

    class Order(BaseModel):
        items: list[Item]
        customer: str

    prompt = [types.Part.from_text(text="Customer: Alice"), "Items: Laptop, 999.99. Mouse, 29.99."]
    result = await ask(Order, prompt, mode=mode, vertex=vertex)
    assert result.customer.lower() == "alice"
    assert sorted((x.name.lower(), x.price) for x in result.items) == [("laptop", 999.99), ("mouse", 29.99)]
