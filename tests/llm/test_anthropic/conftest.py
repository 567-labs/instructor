import importlib.util
import os
from contextlib import closing
from itertools import product

import pytest

import instructor

from .util import models, modes

if not os.getenv("ANTHROPIC_API_KEY"):
    pytest.skip("ANTHROPIC_API_KEY environment variable not set", allow_module_level=True)

if importlib.util.find_spec("anthropic") is None:  # pragma: no cover - optional dependency
    pytest.skip("anthropic package is not installed", allow_module_level=True)


@pytest.fixture(params=list(product(models, modes)))
def claude(request):
    model, mode = request.param
    client = instructor.from_provider(model, mode=mode, max_tokens=1000)
    with closing(client.client):
        yield client
