"""The same public contracts run against every configured model that supports them."""

from collections.abc import Iterable
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

import instructor
from instructor import PDF, Audio, Image, Mode, PDFWithCacheControl, patch
from instructor.core.exceptions import InstructorRetryException
from tests._models import User, turn
from tests.coverage._streams import collect_items, resolve
from tests.llm import shared_config as cases

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@pytest.mark.llm(contract="documented")
@pytest.mark.parametrize("provider", cases.DOCUMENTED)
async def test_current_documented_model(provider, make_client) -> None:
    class ReceiptRevision(BaseModel):
        reference: str
        amount_cents: int
        currency: str
        purchase_order: str | None

    prompt = (
        "Extract only the corrected receipt. Use null for missing fields and report the total in cents. "
        "Superseded receipt RF-004: USD 29.00, purchase order PO-77. "
        "Corrected receipt RF-042: CAD 42.50. No purchase order was issued."
    )
    model, spec = cases.DOCUMENTED[provider], cases.SPECS[provider]
    client = await make_client(model=model)
    assert f"{provider}/{client.default_model}" == model
    assert client.provider is spec.client_provider and client.mode is spec.default_mode(client.default_model)
    limit = cases.COMPLETION_LIMIT.get(provider, "max_tokens")
    result = client.create(ReceiptRevision, turn(prompt), max_retries=1, **{limit: 2048})
    assert result.model_dump() == dict(reference="RF-042", amount_cents=4250, currency="CAD", purchase_order=None)


class Person(User):
    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str, info: ValidationInfo) -> str:
        if not info.context or info.context["name"] != value:
            raise ValueError("Use the name from the request")
        return value.upper()


@pytest.mark.llm(contract="factory")
@pytest.mark.parametrize("provider", cases.FACTORY)
async def test_factory(make_client, asynchronous):
    client = await make_client(asynchronous)
    assert client.create == client.chat.completions.create == client.messages.create
    call = client.messages.create(Person, turn("Extract: {{ name }} is 25 years old."), context={"name": "Jason"})
    user = await resolve(call, asynchronous)
    assert isinstance(user, Person) and (user.name, user.age) == ("JASON", 25)


class Team(BaseModel):
    members: list[User]
    lead: str | None


PEOPLE = [User(name="Alice", age=25), User(name="Bob", age=30)]
TEAM = "Alice is 25. Bob is 30. Include both, in order. The team has no lead."


@pytest.mark.parametrize("provider,mode", cases.MODES)
async def test_sdk_wrapper(provider, mode, make_client, asynchronous):
    client = await make_client(asynchronous, mode=mode)
    name = cases.SPECS[provider].from_function
    assert name
    extra = {flag: asynchronous} if (flag := cases.ASYNC_FLAG.get(provider)) else {}
    wrapped = getattr(instructor, name)(client.client, mode=mode, model=client.default_model, **extra)
    assert wrapped.client is client.client
    assert wrapped.provider is client.provider and wrapped.mode is client.mode
    if mode is Mode.RESPONSES_TOOLS:
        call = wrapped.responses.create_with_completion(input=TEAM, response_model=Team)
    else:
        call = wrapped.create_with_completion(turn(TEAM), Team)
    team, raw = await resolve(call, asynchronous)
    assert isinstance(team, Team) and team.members == PEOPLE and team.lead is None
    assert raw is not None and team._raw_response is raw


@pytest.mark.parametrize("provider", cases.RAW)
async def test_raw(make_client):
    client = await make_client(True)
    result, raw = await client.create_with_completion(turn("Say hello!"), None)
    assert raw is not None and result is raw


class Color(Enum):
    RED = "red"
    BLUE = "blue"


@pytest.mark.parametrize(
    "provider,schema,prompt,expected",
    [
        pytest.param(p, schema, prompt, expected, id=f"{p}-{label}")
        for label, providers, schema, prompt, expected in (
            ("list", cases.CORE, list[User], TEAM, PEOPLE),
            ("int", cases.CORE, int, "Return the number 42.", 42),
            ("bool", cases.CORE, bool, "Is two greater than one?", True),
            ("str", cases.CORE, str, "Return exactly the lowercase words hello world.", "hello world"),
            ("literal", cases.CORE, Literal["red", "blue"], "Select blue.", "blue"),
            ("field", cases.CORE, Annotated[int, Field(description="Tickets booked")], "I booked four tickets.", 4),
            ("union", cases.TYPED, int | str, "Return the integer 42.", 42),
            ("enum", cases.ENUM, Color, "Select blue.", Color.BLUE),
        )
        for p in providers
    ],
)
async def test_schema(make_client, provider, schema, prompt, expected):
    client = await make_client(True, mode=cases.SCHEMA_MODE.get(provider))
    value = await client.create(schema, turn(prompt))
    assert isinstance(value, type(expected)) and value == expected


@pytest.mark.parametrize("provider,mode", cases.STREAMS)
@pytest.mark.parametrize("partial", [False, True], ids=["items", "partial"])
async def test_stream(make_client, mode, asynchronous, partial):
    client = await make_client(asynchronous, mode=mode)
    messages = turn("Extract Alice, who is 25." if partial else TEAM)
    endpoint = client.responses if mode is Mode.RESPONSES_TOOLS else client
    create = endpoint.create_partial if partial else endpoint.create_iterable
    stream = create(messages=messages, response_model=User)
    if mode is Mode.RESPONSES_TOOLS and not partial:
        stream = await resolve(stream, asynchronous)
    items = await collect_items(stream, asynchronous)
    assert items and all(isinstance(item, User) for item in items)
    assert items[-1].model_dump() == PEOPLE[0].model_dump() if partial else items == PEOPLE


class Description(BaseModel):
    summary: str


@pytest.mark.parametrize("provider", cases.TYPED)
@pytest.mark.parametrize("parallel", [False, True], ids=["stream", "parallel"])
async def test_union_items(make_client, parallel):
    client = await make_client(True, mode=Mode.PARALLEL_TOOLS if parallel else None)
    messages = turn("Produce two records: User Alice, age 25, and Description with summary 'python tutorials'.")
    answer = await client.create(Iterable[User | Description], messages)
    items = await collect_items(answer, not parallel)
    assert len(items) == 2 and PEOPLE[0] in items and Description(summary="python tutorials") in items


@pytest.mark.parametrize("provider", cases.VISION)
def test_image(client):
    class Plant(BaseModel):
        fruit: str
        leaf_color: str

    photo = turn(["Name the fruit and leaf color in one word each.", Image.from_path(ASSETS / "image.jpg")])
    plant = client.create(Plant, photo)
    assert plant.fruit.lower() in {"blueberry", "blueberries"} and "green" in plant.leaf_color.lower()


@pytest.mark.parametrize("provider", cases.VISION)
def test_pdf(client, provider):
    class Receipt(BaseModel):
        total: int
        items: list[str]

    pdf = PDFWithCacheControl if provider in cases.BLOCKS else PDF
    messages = turn(["Extract the final total and exact item names.", pdf.from_path(ASSETS / "invoice.pdf")])
    result, raw = client.create_with_completion(messages, Receipt)
    assert result.total == 220
    assert sorted(item.casefold().strip() for item in result.items) == ["english tea", "tofu"]
    if pdf is PDFWithCacheControl:
        assert hasattr(raw.usage, "cache_creation_input_tokens") and hasattr(raw.usage, "cache_read_input_tokens")


@pytest.mark.parametrize("provider", cases.AUDIO)
def test_audio(client, provider):
    speech = turn(["Name this speech or quote its opening words.", Audio.from_path(ASSETS / "gettysburg.wav")])
    answer = client.create(Description, speech, **cases.AUDIO[provider]).summary.lower()
    assert "gettysburg" in answer or "four score and seven years ago" in answer.replace("fourscore", "four score")


@pytest.mark.parametrize("provider", cases.NATIVE_PARTS)
@pytest.mark.parametrize("mode", [Mode.JSON, Mode.TOOLS])
async def test_templated_native_parts(make_client, sdk_types, mode):
    class Product(BaseModel):
        code: int | str
        price: Decimal

    client = await make_client(mode=mode)
    parts = [sdk_types.Part.from_text(text="Item {{ code }}"), "costs $999.99."]
    item = client.create(Product, turn(parts), context={"code": 12345})
    assert str(item.code) == "12345" and item.price == Decimal("999.99")


@pytest.mark.parametrize("provider", cases.SIGNED_CONTENT)
def test_retry_preserves_model_content(client):
    with pytest.raises(InstructorRetryException) as error:
        # Omitting the context makes both replies fail validation.
        client.create(Person, turn("Extract Alice, who is 25."), max_retries=1)
    failure = error.value
    assert failure.failed_attempts and len(failure.failed_attempts) == failure.n_attempts == 2
    for attempt in failure.failed_attempts:
        assert isinstance(attempt.exception, ValidationError)
        assert "Use the name from the request" in str(attempt.exception)
    first = failure.failed_attempts[0].completion
    assert first and failure.create_kwargs and first.candidates[0].content in failure.create_kwargs["contents"]


@pytest.mark.parametrize("provider", cases.BLOCKS)
def test_cached_system_blocks(client, sdk_types):
    story = "<story>Mike is 37 years old.</story>\n" * 400
    block = {"type": "text", "text": story, "cache_control": {"type": "ephemeral"}}
    user, raw = client.create_with_completion(turn("Extract the user."), User, system=[block])
    assert (user.name, user.age) == ("Mike", 37)
    assert isinstance(raw, sdk_types.Message)
    assert raw.usage.cache_creation_input_tokens or raw.usage.cache_read_input_tokens


@pytest.mark.parametrize("provider", cases.BLOCKS)
def test_adaptive_thinking(client):
    question = turn("Which is larger, 9.11 or 9.8?")
    value = client.create(float, question, max_tokens=2000, thinking={"type": "adaptive"}, tool_choice={"type": "auto"})
    assert value == 9.8


@pytest.mark.parametrize("provider", cases.PATCHABLE)
def test_patch_preserves_sdk_resources(client):
    assert client.embeddings is client.client.embeddings
    create = patch(client.client).chat.completions.create
    user = create(model=client.default_model, response_model=User, messages=turn("Alice is 25."))
    assert isinstance(user, User) and (user.name, user.age) == ("Alice", 25)
