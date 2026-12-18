from __future__ import annotations

import pytest
from jinja2 import UndefinedError

from instructor import Mode
from instructor.v2.core.templating import apply_template, handle_templating


def test_unmatched_template_variable_raises():
    """An unmatched {{ }} in the message should raise, not silently disappear."""
    kwargs = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": "Explain what {{ jinja_example }} means, and greet {{ user_name }}.",
            },
        ],
    }

    with pytest.raises(UndefinedError):
        handle_templating(kwargs, Mode.TOOLS, context={"user_name": "Ada"})


def test_raw_block_round_trips_literal_braces():
    """{% raw %}...{% endraw %} should still let literal {{ }} text pass through untouched."""
    kwargs = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": "Here is a literal example: {% raw %}{{ jinja_example }}{% endraw %}, greet {{ user_name }}.",
            },
        ],
    }

    result = handle_templating(kwargs, Mode.TOOLS, context={"user_name": "Ada"})

    assert (
        result["messages"][0]["content"]
        == "Here is a literal example: {{ jinja_example }}, greet Ada."
    )


def test_context_indentation_is_preserved():
    code = "    x = 1\n    if x:\n        y = 2"

    assert apply_template("{{ code }}", {"code": code}) == code


def test_indented_template_with_multiline_context_is_dedented():
    template = "    Summarize:\n    {{ text }}\n    End."

    result = apply_template(template, {"text": "line1\nline2"})

    assert result == "Summarize:\nline1\nline2\nEnd."


def test_indented_template_is_still_dedented():
    template = "    Hello {{ name }}\n    Welcome back."

    assert apply_template(template, {"name": "Ada"}) == "Hello Ada\nWelcome back."
