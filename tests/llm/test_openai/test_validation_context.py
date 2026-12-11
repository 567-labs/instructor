from contextlib import nullcontext

import pytest
from pydantic import BaseModel, Field, ValidationInfo, field_validator

import instructor
from instructor.core.exceptions import InstructorRetryException

from .util import model_modes


class Message(BaseModel):
    content: str = Field(description="The content to be checked")

    @field_validator("content")
    @classmethod
    def check_policy(cls, content: str, info: ValidationInfo) -> str:
        assert info.context is not None
        for word in info.context.get("banned_words", ()):
            if word in content.lower():
                raise ValueError(f"Banned word in content: {word}")
        for word in info.context.get("must_contain_words", ()):
            if word not in content.lower():
                raise ValueError(f"Content must contain {word!r}")
        return content


@model_modes
@pytest.mark.parametrize("alias,word", [("context", "love"), ("context", "hate"), ("validation_context", "hate")])
def test_current_and_legacy_context_enforce_banned_words(client, model, mode, alias, word):
    create = instructor.from_openai(client, mode=mode).chat.completions.create
    options = {
        "model": model,
        "reasoning_effort": "none",
        "max_retries": 0,
        alias: {"banned_words": ["hate", "violence", "discrimination"]},
        "messages": [{"role": "user", "content": f"Say the word `{word}`."}],
    }
    if word == "hate":
        warning = pytest.warns(DeprecationWarning, match="validation_context") if alias != "context" else nullcontext()
        with warning, pytest.raises(InstructorRetryException, match="Banned word in content: hate"):
            create(response_model=Message, **options)
    else:
        assert create(response_model=Message, **options).content == word


@model_modes
def test_context_templates_and_validators_share_the_same_words(model, mode, client):
    words = ["love", "peace", "joy"]
    prompt = "Make a sentence containing {% for word in must_contain_words %}`{{ word }}` {% endfor %}"
    result = instructor.from_openai(client, mode=mode).chat.completions.create(
        model=model,
        reasoning_effort="none",
        response_model=Message,
        messages=[{"role": "user", "content": prompt}],
        context={"must_contain_words": words},
    )
    assert all(word in result.content.lower() for word in words)
