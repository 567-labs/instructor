---
title: Find and replace personal information
description: Extract exact text spans and replace repeated values in a single pass.
---

# PII data extraction and scrubbing

## Overview

The model sees the original document. Use synthetic data for this example.
Before sending real records, check who may receive the data and what your
provider, logs and caches retain. **A model can miss personal information.**
Review the result before sharing it.

## Defining the structures

Ask for each distinct value exactly as written. Limit the placeholder
labels to known categories so the model cannot put arbitrary text in a label.

## Extracting PII data

Install `instructor[openai]` and set `OPENAI_API_KEY` to run the example.

```python
import re
from typing import Literal

import instructor
from pydantic import BaseModel


class Data(BaseModel):
    data_type: Literal["name", "email", "phone", "address", "date", "id", "other"]
    pii_value: str


class PIIDataExtraction(BaseModel):
    private_data: list[Data]

    def scrub_data(self, content: str) -> str:
        replacements: dict[str, str] = {}
        for i, data in enumerate(self.private_data):
            if data.pii_value.strip():
                replacements.setdefault(data.pii_value, f"<{data.data_type}_{i}>")
        if not replacements:
            return content

        values = sorted(replacements, key=len, reverse=True)
        pattern = "|".join(re.escape(value) for value in values)
        return re.sub(pattern, lambda match: replacements[match[0]], content)


if __name__ == "__main__":
    text = "Contact Mina Hart at mina@example.org. Ask for Mina."
    client = instructor.from_provider("openai/gpt-6-luna")
    result = client.create(
        response_model=PIIDataExtraction,
        messages=[
            {
                "role": "system",
                "content": "Copy each distinct piece of personal information verbatim.",
            },
            {"role": "user", "content": text},
        ],
    )
    print(result.scrub_data(text))
```

## Scrubbing PII data

Suppose the model returns `Mina`, `Mina Hart` and `mina@example.org`,
in that order. The scrubbed text looks like this.

```text
Contact <name_1> at <email_2>. Ask for <name_0>.
```

At any position, the longest literal match wins. Repeated values keep the
first label, blank values are ignored, and inserted labels are never
scanned again. Matching is case-sensitive and can replace substrings.
A differently formatted phone number or a name the model missed may remain
visible. Even the placeholders can reveal that two records refer to the
same person.
