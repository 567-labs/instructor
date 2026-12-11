"""Allowlisted live cases. Other features run for the entire configured matrix."""

from typing import Literal

import pytest

from instructor import Provider

_Choice = Literal["union_types", "enum_types", "union_streaming", "response_model_none"]
_TYPED = {Provider.OPENAI, Provider.ANTHROPIC}
_RAW = _TYPED | {Provider.GENAI, Provider.COHERE, Provider.XAI}


def skip_if_unsupported(provider: Provider, feature: _Choice):
    selected = _RAW if feature == "response_model_none" else _TYPED
    if provider not in selected:
        pytest.skip(f"Live {feature} is not enabled for {provider.value}")
