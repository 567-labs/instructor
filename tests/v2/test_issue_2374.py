"""#2374. Cached Gemini requests compile type forms before identifying their schemas."""

import json
from types import SimpleNamespace

from hypothesis import given, strategies as st

from instructor import Mode, Provider, patch
from instructor.cache import AutoCache
from tests.v2._answers import Value


@given(st.text(), st.lists(st.integers(), max_size=5))
def test_cache_accepts_scalar_and_list_responses(text, values):
    def create(**options):
        assert "cache" not in options
        return SimpleNamespace(text=json.dumps(payload))

    call = patch(create=create, provider=Provider.GEMINI, mode=Mode.MD_JSON)
    cache = AutoCache()
    payload = {"content": text}
    assert call(str, messages=[], cache=cache) == text
    payload = {"tasks": [{"value": n} for n in values]}
    assert [row.value for row in call(list[Value], messages=[], cache=cache)] == values
