from itertools import product

import pytest
import vertexai.generative_models as gm

import instructor
from tests._models import User, turn

from .util import models, modes


@pytest.mark.parametrize("model, mode, is_list", product(models, modes, [True, False]))
def test_format_string(model, mode, is_list):
    client = instructor.from_vertexai(gm.GenerativeModel(model), mode=mode)

    content = (
        [gm.Part.from_text("Extract {{name}} is {{age}} years old.")]
        if is_list
        else "Extract {{name}} is {{age}} years old."
    )

    # note that client.chat.completions.create will also work
    resp = client.messages.create(messages=turn(content), response_model=User, context={"name": "Jason", "age": 25})

    assert isinstance(resp, User)
    assert resp.name == "Jason"
    assert resp.age == 25
