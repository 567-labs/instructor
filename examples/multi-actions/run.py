import instructor
import enum

from pydantic import BaseModel, Field
from openai import OpenAI


class Action(enum.Enum):
    CREATE = "create_task"
    DELETE = "close_task"
    UPDATE = "update_task"


class Projects(enum.Enum):
    FRONTLINE_QA_AI = "frontline_qa_ai"
    FUTURE_OF_PROGRAMMING = "future_of_programming"
    PERSONAL_SITE = "personal_site"
    NORDIC_HAMSTRING_CURLS = "nordic_hamstring_curls"


class Buckets(enum.Enum):
    FINANCE = "finance"
    PURVIEW_OPERATIONS = "purview_operations"
    TASKBOT = "taskbot"
    CHECKBOT = "checkbot"
    NIGHT_HACKING = "night_hacking"
    TICKLER = "tickler"


class TaskAction(BaseModel):
    id: int
    method: Action = Field(
        description="Method of creating and closing a task: to close a task, only an ID is required"
    )
    waiting_on: list[int] | None = Field(
        None, description="IDs of tasks that this task is waiting on"
    )
    name: str | None = Field(None, description="Name of the task")
    notes: str | None = Field(None, description="Notes about the task")
    bucket: Buckets | None = Field(
        None, description="Bucket of the task, to set, or update"
    )
    project: Projects | None = Field(
        None, description="Project of the task, to set, or update"
    )


class Response(BaseModel):
    text: str = Field(description="The text of the response")
    task_action: list[TaskAction] | None = Field(
        description="The action to take on the task"
    )


initial_messages: list[instructor.Message] = [
    {
        "role": "system",
        "content": "Propose updates to the task list based on the request. Existing tasks have IDs.",
    },
    {
        "role": "assistant",
        "content": """
        The task is below. When assisting the user, reference the details from this task.

        [BEGIN TASK]
            id: 23
            Name: Create 10 new GIFs
            Description: Create 10 new GIFs for the Taskbot page on the user's personal site. They should be similar to the existing GIFs, but with different use cases.
            Projects: Personal site
            Buckets: Taskbot
            Updates:
        [BEGIN UPDATE]
            **User Update - September 01, 2023 03:58:00 PM EDT**
            The user plans to create the GIFs in the background as they work through their daily tasks. They aim to produce about one to two GIFs per day. If this plan doesn't work, they will reconsider their strategy.
        [END UPDATE]
        [END TASK]
    """,
    },
    {"role": "assistant", "content": "What's up with this task?"},
    {
        "role": "user",
        "content": "Change it to 20, then make a new task for when its done make 20 more that moves.",
    },
]

if __name__ == "__main__":
    with OpenAI() as sdk:
        response = instructor.from_openai(sdk).create(
            messages=initial_messages, response_model=Response, model="gpt-6-luna"
        )
        print(response.model_dump_json(indent=2))
