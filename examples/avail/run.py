from pydantic import BaseModel, Field
from typing import Literal
from collections.abc import Iterable
from datetime import datetime, timedelta

from openai import OpenAI
import instructor


class DateRange(BaseModel):
    explain: str = Field(
        ...,
        description="Source text supporting the dates and recurrence.",
    )
    repeats: Literal["daily", "weekly", "monthly", None] = Field(
        default=None,
        description="Recurrence interval, or null for a one-time event.",
    )
    days_of_week: list[
        Literal[
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            None,
        ]
    ] = Field(
        ...,
        description="Days to which the interval applies.",
    )
    time_start: datetime = Field(
        description="The start of the first time range in the day."
    )
    time_end: datetime = Field(
        description="The end of the first time range in the day."
    )


class AvailabilityResponse(BaseModel):
    availability: list[DateRange]


def prepare_dates(n: int = 7) -> str:
    today = datetime.now().date()
    return "\n".join(
        (today + timedelta(days=i)).strftime("%A, %Y-%m-%d") for i in range(n)
    )


def parse_availability(text: str) -> Iterable[AvailabilityResponse]:
    with OpenAI() as sdk:
        return instructor.from_openai(sdk).create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "Extract the dates and recurrence of each schedule.",
                },
                {
                    "role": "user",
                    "content": text,
                },
                {
                    "role": "user",
                    "content": f"To help you understand the dates, here are the next 7 days: {prepare_dates()}",
                },
            ],
            response_model=Iterable[AvailabilityResponse],
        )


if __name__ == "__main__":
    text = """
    #1

    12/8-12/24
    9am - 5pm Monday - Saturday
    10am - 5pm Sunday

    #2
    We are open Friday, after Thanksgiving, and then Saturdays and Sundays 9 a.m. till dusk.
    """
    schedules = parse_availability(text)
    for schedule in schedules:
        print(schedule.model_dump_json(indent=2))
