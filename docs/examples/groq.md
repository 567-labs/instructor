---
title: Extract company facts with Groq
description: Use Groq's native SDK and a Pydantic response model to extract facts from a description.
---

# Extract company facts with Groq

Install `instructor[groq]` and set `GROQ_API_KEY`. This example wraps an
existing SDK client and requests [structured outputs](https://console.groq.com/docs/structured-outputs)
from GPT-OSS 20B. It sends the supplied text to Groq.

```python
--8<-- "examples/groq/groq_example.py"
```

Check each extracted fact against your source. The schema checks the
structure of the response. For async calls and client construction, see
the [Groq integration](../integrations/groq.md).
