from contextlib import closing
from itertools import product

import pytest

import instructor

from .util import models, modes


@pytest.fixture(params=list(product(models, modes)))
def claude(request):
    model, mode = request.param
    client = instructor.from_provider(model, mode=mode, max_tokens=1000)
    with closing(client.client):
        yield client
