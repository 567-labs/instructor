---
title: Save validated records with SQLModel
description: Share field definitions between an Instructor response and a database row while keeping primary keys out of the model request.
---

# Save validated records with SQLModel

Define the fields you want to extract in a regular [SQLModel](https://sqlmodel.tiangolo.com/).
Inherit those fields in a table class and add the columns owned by your
application or database. Instructor only sends the extraction schema.

## Quick start example

Install `instructor[openai,sqlmodel]` and set `OPENAI_API_KEY`. The
[runnable example](https://github.com/567-labs/instructor/blob/main/examples/sqlmodel/run.py)
extracts a `Hero` and inserts a `HeroRow` into an in-memory SQLite
database. It wraps an existing SDK client to close it when the script
finishes.

```python
--8<-- "examples/sqlmodel/run.py"
```

## Model definition strategies

- `Hero` declares a name and a power level from 1 to 100. Instructor
  validates the response before the application sees it.
- `HeroRow` adds `id`. The ID is absent from `Hero.model_json_schema()`
  and SQLite assigns it on insert.
- `HeroRow.model_validate(hero)` checks the data explicitly. A SQLModel
  table constructor can skip field validation. After the commit,
  `session.refresh(row)` loads the generated ID.

Keep credentials, timestamps and tenant IDs out of the extraction model.
If the record needs a foreign key, look it up and authorize it in
application code before saving the row.

### Field validation and constraints

Use Pydantic validators on the extraction model, and use
`sqlmodel.Field` for database attributes such as `primary_key`.

```python
from datetime import datetime, timezone

from pydantic import field_validator
from sqlmodel import Field, SQLModel


class Customer(SQLModel):
    name: str = Field(min_length=1)
    email: str

    @field_validator("email")
    @classmethod
    def check_domain(cls, value: str) -> str:
        local, _, domain = value.partition("@")
        if not local or domain.lower() != "example.org":
            raise ValueError("Expected an address at example.org")
        return value


class CustomerRow(Customer, table=True):
    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


customer = Customer(name="Mina", email="mina@example.org")
row = CustomerRow.model_validate(customer)
```

This checks the domain and requires a local part. For full email syntax
validation use Pydantic's `EmailStr` with `email-validator` installed.
Check your database's timestamp handling if you need to preserve the
time zone when you read the row back.

## Testing strategies

You can test the database step without a provider call. Run this from
the repository root.

```python
from sqlmodel import Session, SQLModel, create_engine

from examples.sqlmodel.run import Hero, HeroRow, save

engine = create_engine("sqlite://")
SQLModel.metadata.create_all(engine)
with Session(engine) as session:
    row = save(Hero(name="Nova", power_level=7), session)
    hero_id = row.id

with Session(engine) as session:
    stored = session.get(HeroRow, hero_id)
    assert stored is not None and stored.power_level == 7
engine.dispose()
```

## FastAPI integration

Share an engine across the application. Give each request its own
session. Use a separate response type if callers should see only a
subset of columns. With asynchronous endpoints, avoid blocking the event
loop with synchronous database operations.

See [Instructor with FastAPI](../concepts/fastapi.md) and
[SQLModel's session dependency example](https://sqlmodel.tiangolo.com/tutorial/fastapi/session-with-dependency/).

## Performance optimization

For several records from one document, ask for a
[list of records](../concepts/lists.md) and validate the collection
before inserting it in one transaction. Keep provider requests outside
long-running transactions. If your application retries a write, use an
application-owned unique key so a retry cannot create a duplicate record.

## Environment configuration

Install `pydantic-settings` if you want to configure the engine from
`DATABASE_URL` or a local `.env` file. The default here stays in memory.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlmodel import create_engine


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite://"


engine = create_engine(Settings().database_url)
```

Keep your provider key in the SDK's environment. Keep secrets and
database connection strings out of version control.
