---
title: Program of Thought with bounded arithmetic
description: Translate a word problem into arithmetic data and compute an exact result in Python.
---

# Program of Thought

A model can choose a calculation while your application handles the
arithmetic. For a sale price of 360 and a markup of 20% on cost,
the cost is `360 × 100 / 120 = 300`. This calculation needs just
two operations.

```json
{
  "start": 360,
  "steps": [
    {"op": "multiply", "value": 100},
    {"op": "divide", "value": 120}
  ]
}
```

The [runnable example](https://github.com/567-labs/instructor/blob/main/examples/calculation/run.py)
accepts four operation names and bounded integers. It rejects division by
zero and more than 16 steps. Python's `Fraction` keeps intermediate
results exact. Only application code performs the operations.

```python
--8<-- "examples/calculation/run.py"
```

Install `instructor[openai]` and set `OPENAI_API_KEY` to translate a
question. To check a proposed calculation offline, pass the JSON to
`Calculation.model_validate_json` and call `evaluate()`.

Check that the proposed operations fit the question. A model can confuse a
markup on cost with a margin on the sale price, even when the arithmetic
is correct. Never pass model output to Python's `exec` or `eval`.

See the [Program of Thoughts paper](https://arxiv.org/abs/2211.12588) and
the related [Faithful Chain of Thought example](faithful_cot.md).
