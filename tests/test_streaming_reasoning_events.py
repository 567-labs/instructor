"""Responses streams interleave JSON arguments and reasoning events."""

import pytest
from hypothesis import example, given, strategies as st
from openai.types.responses import (
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
)

from instructor.dsl.partial import PartialBase
from instructor.mode import Mode
from tests.coverage._streams import collect_items, stream_source

EVENTS = [
    (ResponseFunctionCallArgumentsDeltaEvent, "response.function_call_arguments.delta", "delta", {}),
    (ResponseReasoningSummaryTextDeltaEvent, "response.reasoning_summary_text.delta", "delta", {"summary_index": 0}),
    (ResponseReasoningSummaryTextDoneEvent, "response.reasoning_summary_text.done", "text", {"summary_index": 0}),
]

SYNC, ASYNC = PartialBase.extract_json, PartialBase.extract_json_async


def event(index, kind, text, tool_index):
    if kind is None:
        return object()
    schema, event_type, field, fields = EVENTS[kind]
    slot = tool_index if kind == 0 else 0
    payload = {"type": event_type, "item_id": f"item-{slot}", "output_index": slot, "sequence_number": index}
    return schema.model_validate({**payload, field: text, **fields})


@pytest.mark.parametrize("mode", [Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS])
@pytest.mark.parametrize(
    "extract,callback", [(SYNC, "off"), (SYNC, "sync"), (ASYNC, "off"), (ASYNC, "sync"), (ASYNC, "async")]
)
@given(
    tool_index=st.integers(0, 1),
    parts=st.lists(st.tuples(st.sampled_from([0, 1, 2, None]), st.text(max_size=12)), max_size=15),
)
@example(tool_index=1, parts=[(1, "thinking"), (None, ""), (0, '{"ok":true}')])
async def test_only_arguments_reach_the_json_decoder(mode, extract, callback, tool_index, parts):
    """5d12a39d. Unknown events must not leak into arguments or reasoning summaries."""
    asynchronous = extract is ASYNC
    events = [event(i, kind, text, tool_index) for i, (kind, text) in enumerate(parts)]
    observed = []

    async def receive(event):
        observed.append(event)

    options = {"off": {}, "async": {"on_event": receive}, "sync": {"on_event": observed.append}}[callback]
    result = extract(stream_source(events, asynchronous), mode, **options)
    assert await collect_items(result, asynchronous) == [text for kind, text in parts if kind == 0]
    summaries = [events[i] for i, (kind, _) in enumerate(parts) if kind in (1, 2)]
    assert observed == (summaries if options else [])
