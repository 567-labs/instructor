"""One managed SDK call per combination of Writer model, mode and evaluation."""

import os
from itertools import product

import pytest

import instructor


@pytest.fixture(
    params=list(product(["palmyra-x4", "palmyra-x5"], [instructor.Mode.WRITER_TOOLS, instructor.Mode.WRITER_JSON])),
    ids=lambda spec: f"{spec[0]}-{spec[1].name}",
)
def writer(request):
    if not os.getenv("WRITER_API_KEY"):
        pytest.skip("WRITER_API_KEY is required")
    sdk = pytest.importorskip("writerai")
    model, mode = request.param

    async def extract(schema, text, *, asynchronous=False, system=None, **options):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": text})
        if asynchronous:
            async with sdk.AsyncWriter() as client:
                return await instructor.from_writer(client, mode=mode).chat.completions.create(
                    schema, messages, model=model, **options
                )
        with sdk.Writer() as client:
            return instructor.from_writer(client, mode=mode).chat.completions.create(
                schema, messages, model=model, **options
            )

    return extract
