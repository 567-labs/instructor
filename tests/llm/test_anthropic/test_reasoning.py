from pydantic import BaseModel

import instructor
from instructor.models import _EXAMPLES
from tests._models import turn


class Answer(BaseModel):
    answer: float


async def test_reasoning(own_sdk):
    client = instructor.from_provider(_EXAMPLES["anthropic"])
    await own_sdk(client.client)
    result = client.create(
        Answer,
        turn("Which is larger, 9.11 or 9.8?"),
        max_tokens=2000,
        thinking={"type": "adaptive"},
        tool_choice={"type": "auto"},
    )
    assert isinstance(result, Answer) and result.answer == 9.8
