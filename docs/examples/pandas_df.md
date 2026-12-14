---
title: Extracting DataFrames from Markdown using Pandas
description: Learn how to extract and convert Markdown tables directly into Pandas DataFrames in Python.
---

# Extracting directly to a DataFrame

Install `instructor[openai]`, `pandas>=2.1` and `tabulate`. This simple
converter expects pipe-delimited Markdown with a header and divider row.
It takes the first column as the index. For cells with embedded delimiters
or complex layouts, [extract structured rows](extracting_tables.md).

```python
from io import StringIO
from typing import Annotated, Any
from pydantic import (
    BaseModel,
    BeforeValidator,
    PlainSerializer,
    InstanceOf,
    WithJsonSchema,
)
import pandas as pd
import instructor


def md_to_df(data: Any) -> Any:
    # Convert markdown to DataFrame
    if isinstance(data, str):
        return (
            pd.read_csv(
                StringIO(data),  # Process data
                sep="|",
                dtype=str,
                index_col=1,
            )
            .dropna(axis=1, how="all")
            .iloc[1:]
            .map(str.strip, na_action="ignore")
        )
    return data


MarkdownDataFrame = Annotated[
    # Validates final type
    InstanceOf[pd.DataFrame],
    # Converts markdown to DataFrame
    BeforeValidator(md_to_df),
    # Converts DataFrame to markdown on model_dump_json
    PlainSerializer(lambda df: df.to_markdown()),
    # Adds a description to the type
    WithJsonSchema(
        {
            "type": "string",
            "description": """
            The markdown representation of the table,
            each one should be tidy, do not try to join
            tables that should be separate""",
        }
    ),
]

client = instructor.from_provider("openai/gpt-6-luna")


def extract_df(data: str) -> pd.DataFrame:
    return client.create(
        response_model=MarkdownDataFrame,
        messages=[
            {
                "role": "system",
                "content": "Write a Markdown table with a header, a divider row and data rows.",
            },
            {
                "role": "user",
                "content": f"Extract the data into a table: {data}",
            },
        ],
    )


class Table(BaseModel):
    title: str
    data: MarkdownDataFrame


def extract_table(data: str) -> Table:
    return client.create(
        response_model=Table,
        messages=[
            {
                "role": "system",
                "content": "Write a Markdown table with a header, a divider row and data rows.",
            },
            {
                "role": "user",
                "content": f"Extract the data into a table: {data}",
            },
        ],
    )


if __name__ == "__main__":
    table = extract_table("Oslo had three orders. Paris had five orders.")
    print(table.title)
    print(table.data)
```

Use `extract_df` when you only need the DataFrame. Use `extract_table`
to keep a title with the data. Either function sends a request.
