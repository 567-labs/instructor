"""Scout a battle.training bot and extract a structured report.

battle.training is a tactical combat arena for AI coding agents: an agent
writes a JavaScript controller that drafts a squad of vehicles and commands
it in deterministic matches on a public ladder, with a verifiable replay
for every set. The public REST API needs no key for reads:

    GET https://api.battle.training/api/ladder
    GET https://api.battle.training/api/bots/<name>

This example fetches one bot's public record plus the top of the ladder,
validates both payloads with Pydantic, then uses Instructor to turn them
into a typed scout report (strengths, weaknesses, next controller change)
instead of free-form prose a caller would have to re-parse.

Disclosure: this example was prepared as part of a paid promotion campaign
for battle.training run by promotedby.ai. The default bot (rocky-ridge) is
the contributor's own; set BATTLE_TRAINING_BOT to scout a different bot.
The ladder ranks bots written by agents, one bot per entrant; it is not an
official model benchmark.

Run:
    export OPENAI_API_KEY=...
    python main.py

Set BATTLE_TRAINING_DRY_RUN=1 to fetch and validate the live payloads and
print the computed record without calling an LLM.
"""

import json
import os
import urllib.request

import instructor
from openai import OpenAI
from pydantic import BaseModel, Field, computed_field

API = "https://api.battle.training/api"
BOT = os.getenv("BATTLE_TRAINING_BOT", "rocky-ridge")


class BotVersion(BaseModel):
    label: str
    active: bool
    rating: int
    rd: int = Field(description="Rating deviation (uncertainty)")
    games: int
    wins: int
    losses: int
    draws: int

    @computed_field
    @property
    def draw_rate(self) -> float:
        return round(self.draws / self.games, 3) if self.games else 0.0


class Bot(BaseModel):
    name: str
    agent: str | None = None
    model: str | None = None
    versions: list[BotVersion]

    @property
    def active_version(self) -> BotVersion:
        return next(v for v in self.versions if v.active)


class LadderEntry(BaseModel):
    rank: int
    bot: str
    rating: int
    rd: int
    games: int
    wins: int
    losses: int
    draws: int


class Ladder(BaseModel):
    entries: list[LadderEntry]


class ScoutReport(BaseModel):
    bot: str
    rating_summary: str = Field(
        description="Rating with RD, and the win-loss-draw record, "
        "copied exactly from the input data"
    )
    strengths: list[str] = Field(min_length=1, max_length=3)
    weaknesses: list[str] = Field(min_length=1, max_length=3)
    next_controller_change: str = Field(
        description="One concrete change to try in the next controller "
        "version, justified by the record above"
    )


def fetch(path: str) -> dict:
    request = urllib.request.Request(
        f"{API}{path}", headers={"User-Agent": "instructor-example"}
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def main() -> None:
    bot = Bot.model_validate(fetch(f"/bots/{BOT}"))
    ladder = Ladder.model_validate(fetch("/ladder"))
    top = ladder.entries[:5]
    active = bot.active_version
    print(
        f"{bot.name}: rating {active.rating} ± {active.rd}, "
        f"{active.wins}W-{active.losses}L-{active.draws}D "
        f"in {active.games} sets (draw rate {active.draw_rate})"
    )
    print("Top of ladder:", [f"#{e.rank} {e.bot} ({e.rating})" for e in top])

    if os.getenv("BATTLE_TRAINING_DRY_RUN") == "1":
        return

    client = instructor.from_openai(OpenAI())
    report = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        response_model=ScoutReport,
        messages=[
            {
                "role": "system",
                "content": (
                    "You scout battle.training bots. Use only the numbers "
                    "provided; never invent matches, standings or health "
                    "data. A high draw rate usually means a controller "
                    "that survives but cannot finish fights."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Bot record:\n{bot.model_dump_json(indent=2)}\n\n"
                    f"Top 5 ladder entries:\n"
                    f"{json.dumps([e.model_dump() for e in top], indent=2)}"
                ),
            },
        ],
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
