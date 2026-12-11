"""Keep the latest state of each task as more transcript segments arrive."""

from collections.abc import Iterable
from openai import OpenAI
from pydantic import BaseModel

import instructor


class ActionItem(BaseModel):
    slug: str
    title: str
    is_completed: bool


def process_transcript(transcript: Iterable[str]) -> dict[str, ActionItem]:
    state: dict[str, ActionItem] = {}
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        for segment in transcript:
            previous = "\n".join(item.model_dump_json() for item in state.values())
            changes = client.create_iterable(
                response_model=ActionItem,
                messages=[
                    {
                        "role": "system",
                        "content": "Extract new or changed tasks. Reuse an existing slug when the task changes. Mark a task complete only when the speaker confirms it.",
                    },
                    {
                        "role": "user",
                        "content": f"Current tasks\n{previous}\nNew text\n{segment}",
                    },
                ],
            )
            for item in changes:
                state[item.slug] = item
                print("DONE" if item.is_completed else "TODO", item.title)
    return state


transcript = """
Bob: Great, Carol. I'll handle the back-end optimization then.

Alice: Perfect. Now, after the authentication system is improved, we have to integrate it with our new billing system. That's a medium priority task.

Bob: Sure, but I'll need to complete the back-end optimization of the authentication system first, so it's dependent on that.

Jason: The backend optimization was finished last week actually.

Alice: Understood. Lastly, we also need to update our user documentation to reflect all these changes. It's a low-priority task but still important.
""".strip().split("\n\n")


if __name__ == "__main__":
    process_transcript(transcript)
