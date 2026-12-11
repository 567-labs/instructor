"""VertexAI-specific tests for mixed content types.

Tests VertexAI's ability to handle mixed content with gm.Part objects.
"""

from itertools import product

import pytest
import vertexai.generative_models as gm
from pydantic import BaseModel

import instructor

from .util import models, modes


class Item(BaseModel):
    name: str
    price: float


class Order(BaseModel):
    items: list[Item]
    customer: str


@pytest.mark.parametrize("model, mode", product(models, modes))
def test_mixed_content_types(model, mode):
    client = instructor.from_vertexai(gm.GenerativeModel(model), mode)
    content = [
        "Order Details:",
        gm.Part.from_text("Customer: Alice"),
        gm.Part.from_text("Items:"),
        "Name: Laptop, Price: 999.99",
        "Name: Mouse, Price: 29.99",
    ]

    resp = client.create(response_model=Order, messages=[{"role": "user", "content": content}])

    assert sorted((x.name.lower(), x.price) for x in resp.items) == [("laptop", 999.99), ("mouse", 29.99)]
    assert resp.customer.lower() == "alice"
