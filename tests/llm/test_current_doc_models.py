"""Exercise the public model IDs used in the current provider guides."""

import pytest
from pydantic import BaseModel

import instructor
from instructor.models import _EXAMPLES
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS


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


@pytest.mark.llm(contract="documented")
@pytest.mark.parametrize(
    "model", [pytest.param(model, id=key) for key, model in _EXAMPLES.items() if key not in {"bedrock", "azure_openai"}]
)
async def test_current_documented_model(own_sdk, model: str) -> None:
    prefix, _, name = model.partition("/")
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[prefix]]
    client = instructor.from_provider(model)
    await own_sdk(client.client)
    assert client.provider is spec.client_provider and client.mode is spec.default_mode(name)
    assert client.default_model == name
    options: instructor.RequestOptions = (
        {"max_completion_tokens": 2048} if model.startswith("openai/") else {"max_tokens": 2048}
    )
    result = client.create(
        response_model=ReceiptRevision, messages=[{"role": "user", "content": PROMPT}], max_retries=1, **options
    )
    assert result.model_dump() == dict(reference="RF-042", amount_cents=4250, currency="CAD", purchase_order=None)
