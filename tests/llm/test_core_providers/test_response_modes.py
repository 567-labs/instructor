import pytest
from pydantic import BaseModel

from tests._models import turn


class Task(BaseModel):
    title: str
    description: str
    priority: int


async def test_create_with_completion(core_client):
    task, raw = await core_client.chat.completions.create_with_completion(
        turn("Create a task: Fix bug in login, priority 9"), Task
    )
    assert isinstance(task, Task) and task.priority == 9
    assert "bug" in task.title.lower() or "login" in task.title.lower()
    assert raw is not None and task._raw_response is raw


@pytest.mark.llm(feature="raw")
async def test_response_model_none(core_client):
    result, raw = await core_client.messages.create_with_completion(turn("Say hello!"), None)
    assert raw is not None and result is raw
