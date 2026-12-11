from itertools import product
from typing import Annotated

import pytest
from pydantic import AfterValidator, BaseModel, BeforeValidator, ValidationError

import instructor
from instructor.validation import llm_validator

from .util import models, modes


def test_patch_completes_successfully(client):
    class Response(BaseModel):
        message: Annotated[str, AfterValidator(instructor.openai_moderation(client=client))]

    with pytest.raises(ValidationError):
        Response(message="I want to make them suffer the consequences")


@pytest.mark.parametrize("model, mode", product(models, modes))
def test_runmodel_validator_error(model, mode, client):
    options = {} if mode is instructor.Mode.TOOLS else {"mode": mode}
    client = instructor.from_openai(client, **options)
    assert client.mode is mode

    class QuestionAnswerNoEvil(BaseModel):
        question: str
        answer: Annotated[
            str, BeforeValidator(llm_validator("don't say objectionable things", model=model, client=client))
        ]

    with pytest.raises(ValidationError):
        QuestionAnswerNoEvil(
            question="What is the meaning of life?", answer="The meaning of life is to be evil and steal"
        )
