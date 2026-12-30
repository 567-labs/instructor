from __future__ import annotations

import pytest
from jinja2 import UndefinedError

from instructor import Mode
from instructor.v2.core.templating import handle_templating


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


def test_genai_process_message_preserves_non_content_and_none_parts() -> None:
    """Non-Content items (e.g. types.File) and Content(parts=None) pass through unchanged."""
    types = pytest.importorskip("google.genai.types")
    from instructor.v2.providers.genai.templating import process_message

    uploaded_file = types.File(
        name="files/report-123",
        uri="https://generativelanguage.googleapis.com/v1beta/files/report-123",
        mime_type="application/pdf",
    )
    empty_content = types.Content(role="user", parts=None)

    assert (
        process_message(uploaded_file, {"name": "Ada"}, lambda t, _: t) is uploaded_file
    )
    assert process_message("raw text", {"name": "Ada"}, lambda t, _: t) == "raw text"
    assert (
        process_message(empty_content, {"name": "Ada"}, lambda t, _: t) is empty_content
    )


def test_genai_handle_templating_preserves_file_in_mixed_contents() -> None:
    """Mixed contents with types.File and types.Content template only Content parts."""
    types = pytest.importorskip("google.genai.types")

    uploaded_file = types.File(
        name="files/report-123",
        uri="https://generativelanguage.googleapis.com/v1beta/files/report-123",
        mime_type="application/pdf",
    )
    text_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text="Summarize this for {{ name }}.")],
    )

    result = handle_templating(
        {"contents": [uploaded_file, text_content]},
        Mode.GENAI_TOOLS,
        context={"name": "Ada"},
    )

    assert result["contents"][0] is uploaded_file
    assert result["contents"][1].parts[0].text == "Summarize this for Ada."
