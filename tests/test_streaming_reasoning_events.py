"""Responses streams interleave JSON arguments and reasoning events."""

import pytest
from hypothesis import given, strategies as st
from openai.types.responses import (
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
)

from instructor.dsl.partial import PartialBase
from instructor.mode import Mode
from tests.coverage._streams import async_items


@pytest.mark.parametrize("mode", [Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS])
@pytest.mark.parametrize(
    "asynchronous,callback", [(False, "off"), (False, "sync"), (True, "off"), (True, "sync"), (True, "async")]
)
@given(order=st.lists(st.integers(0, 2), max_size=15))
async def test_only_arguments_reach_the_json_decoder(mode, asynchronous, callback, order):
    """5d12a39d. Route reasoning summaries to the callback and arguments to the parser."""
    events, expected, summaries, observed = [], [], [], []
    for index, kind in enumerate(order):
        fields = {"item_id": "item", "output_index": 0, "sequence_number": index}
        if kind == 0:
            events.append(
                ResponseFunctionCallArgumentsDeltaEvent.model_validate(
                    dict(fields, type="response.function_call_arguments.delta", delta=str(index))
                )
            )
            expected.append(str(index))
        else:
            fields["summary_index"] = 0
            summary = (
                ResponseReasoningSummaryTextDeltaEvent.model_validate(
                    dict(fields, type="response.reasoning_summary_text.delta", delta=str(index))
                )
                if kind == 1
                else ResponseReasoningSummaryTextDoneEvent.model_validate(
                    dict(fields, type="response.reasoning_summary_text.done", text=str(index))
                )
            )
            events.append(summary)
            summaries.append(summary)

    async def receive(event):
        observed.append(event)

    options = {} if callback == "off" else {"on_event": receive if callback == "async" else observed.append}
    if asynchronous:
        chunks = [s async for s in PartialBase.extract_json_async(async_items(events), mode, **options)]
    else:
        chunks = list(PartialBase.extract_json(iter(events), mode, **options))
    assert chunks == expected
    assert observed == ([] if callback == "off" else summaries)
