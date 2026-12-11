from pydantic import BaseModel

from tests._models import turn

from .capabilities import skip_if_unsupported


class Task(BaseModel):
    title: str
    description: str
    priority: int


async def test_create_method(core_client):
    assert core_client.create == core_client.chat.completions.create == core_client.messages.create
    task = await core_client.create(Task, turn("Create a task: Fix bug in login, high priority (9)"))
    assert isinstance(task, Task) and task.priority == 9
    assert "bug" in task.title.lower() or "login" in task.title.lower()


async def test_create_with_completion(core_client):
    task, raw = await core_client.chat.completions.create_with_completion(
        turn("Task: Deploy to production, priority 10"), Task
    )
    assert isinstance(task, Task) and task.priority == 10
    assert raw is not None and task._raw_response is raw


async def test_response_model_none(core_client):
    skip_if_unsupported(core_client.provider, "response_model_none")
    assert await core_client.messages.create(None, turn("Say hello!")) is not None
