"""One managed SDK call per combination of Writer model, mode and evaluation."""

import os

import pytest

import instructor
from instructor.models import _EXAMPLES


@pytest.fixture(params=[instructor.Mode.TOOLS, instructor.Mode.MD_JSON], ids=lambda mode: mode.name)
def writer(request):
    if not os.getenv("WRITER_API_KEY"):
        pytest.skip("WRITER_API_KEY is required")
    sdk = pytest.importorskip("writerai")
    model, mode = _EXAMPLES["writer"].partition("/")[2], request.param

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
