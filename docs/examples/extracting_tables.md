---
title: Extract tables from an image
description: Stream tables from an image and validate the shape of every row with Pydantic.
---

# Extract tables from an image

A table can have empty cells, product codes with leading zeros or entries
containing a vertical bar. Ask for column names and rows of strings so none
of these values has to survive a Markdown parser. Use `null` for missing
cells. A Pydantic validator checks the width of every row.

Install `instructor[openai]` and set `OPENAI_API_KEY`. Run the
[example](https://github.com/567-labs/instructor/blob/main/examples/vision/run_table.py)
with an image URL you're authorized to share with OpenAI.

```sh
python examples/vision/run_table.py "$IMAGE_URL"
```

```python
--8<-- "examples/vision/run_table.py"
```

Each completed table arrives separately. If a later table is invalid,
iteration can raise after you received the earlier tables. Collect the whole
stream first if you need to commit its results together. Compare cell
values and units with the source image before using them.

See [working with a DataFrame](tables_from_vision.md) for Markdown export,
or [using images](../concepts/multimodal.md) for other input formats.
