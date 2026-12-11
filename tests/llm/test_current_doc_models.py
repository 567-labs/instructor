"""Exercise the public model IDs used in the current provider guides."""

import os

import pytest
from pydantic import BaseModel

import instructor
from instructor.models import _EXAMPLES


class ExtractedNumber(BaseModel):
    value: int


@pytest.mark.llm
@pytest.mark.parametrize(
    "model,credential",
    [
        pytest.param(model, f"{key.upper()}_API_KEY", id=key)
        for key, model in _EXAMPLES.items()
        if key not in {"bedrock", "azure_openai"}
    ],
)
async def test_current_documented_model(own_sdk, model: str, credential: str) -> None:
    if not os.getenv(credential):
        pytest.skip(f"{credential} is not configured")
    mode = instructor.Mode.MD_JSON if model.startswith("perplexity/") else instructor.Mode.TOOLS
    client = instructor.from_provider(model, mode=mode)
    await own_sdk(client.client)
    options: instructor.RequestOptions = (
        {"max_completion_tokens": 2048} if model.startswith("openai/") else {"max_tokens": 2048}
    )
    result = client.create(
        response_model=ExtractedNumber,
        messages=[{"role": "user", "content": "Extract the integer 42."}],
        max_retries=1,
        **options,
    )
    assert result.value == 42
