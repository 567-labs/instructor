"""Exercise the public model IDs used in the current provider guides."""

import os

import pytest
from pydantic import BaseModel

import instructor
from instructor.models import _EXAMPLES


class ReceiptRevision(BaseModel):
    reference: str
    amount_cents: int
    currency: str
    purchase_order: str | None


PROMPT = (
    "Extract only the corrected receipt. Use null for missing fields and report the total in cents. "
    "Superseded receipt RF-004: USD 29.00, purchase order PO-77. "
    "Corrected receipt RF-042: CAD 42.50. No purchase order was issued."
)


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
        response_model=ReceiptRevision, messages=[{"role": "user", "content": PROMPT}], max_retries=1, **options
    )
    assert result.model_dump() == dict(reference="RF-042", amount_cents=4250, currency="CAD", purchase_order=None)
