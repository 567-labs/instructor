"""Warm-call budgets. SDK import time is measured separately."""

from functools import partial
from timeit import repeat

import pytest

from instructor.core.retry import extract_messages
from instructor.utils import combine_system_messages, extract_system_messages, update_genai_kwargs

system = "You are a helpful assistant."
blocks = [{"type": "text", "text": system}]
messages = [{"role": "system", "content": system}, {"role": "user", "content": "hello"}]
config = {"max_tokens": 2000, "temperature": 0.5, "n": 1, "top_p": 0.9, "stop": ["###"]}


@pytest.mark.parametrize(
    "fn,args,calls,budget",
    [
        *(
            (extract_messages, (arg,), 10_000, 0.1)
            for arg in (
                {"messages": messages},
                {"contents": [{"parts": ["hi"]}]},
                {"chat_history": [{"message": "hi"}]},
                {},
            )
        ),
        *((combine_system_messages, (a, b), 10_000, 0.2) for a in (system, blocks, None) for b in (system, blocks)),
        *((extract_system_messages, (messages[i:],), 10_000, 0.2) for i in range(3)),
        (update_genai_kwargs, ({"messages": messages, "generation_config": config}, {}), 1000, 0.2),
    ],
)
def test_warm_call_budget(fn, args, calls, budget):
    run = partial(fn, *args)
    run()
    assert min(repeat(run, number=calls, repeat=3)) < budget
