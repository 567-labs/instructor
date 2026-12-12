"""Extract a hero and let SQLite assign its ID. Requires instructor[openai,sqlmodel]."""

from openai import OpenAI
from sqlmodel import Field, Session, SQLModel, create_engine

from instructor import from_openai


class Hero(SQLModel):
    name: str
    power_level: int = Field(ge=1, le=100)


class HeroRow(Hero, table=True):
    id: int | None = Field(default=None, primary_key=True)


def save(hero: Hero, session: Session) -> HeroRow:
    row = HeroRow.model_validate(hero)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


if __name__ == "__main__":
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with OpenAI() as sdk, Session(engine) as session:
        client = from_openai(sdk, model="gpt-6-luna")
        hero = client.create(
            response_model=Hero,
            messages=[{"role": "user", "content": "Nova has power level 7."}],
        )
        print(save(hero, session))
