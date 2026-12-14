---
title: Faithful Chain of Thought with a deterministic solver
description: Inspect a model's proposed operations and compute an answer from the same validated representation.
---

# Faithful Chain of Thought

Translate a question into a symbolic representation, then derive the
answer by running a trusted solver. The answer follows from operations
you can inspect. You still need to check that the translation fits the
question.

Suppose a parking lot contains three cars. Two arrive and then two more
arrive. The [arithmetic example](program_of_thought.md) represents the
initial count and the two arrivals as data.

```json
{
  "start": 3,
  "steps": [
    {"op": "add", "value": 2},
    {"op": "add", "value": 2}
  ]
}
```

`Calculation.model_validate_json` validates that plan. Its `evaluate()`
method returns seven. If the second arrival were omitted, the same solver
would return five. This makes the error easy to trace to the translation.

For tasks with shared prerequisites, use a
[validated dependency graph](../../examples/planning-tasks.md). Keep
execution in application code and treat generated plans as untrusted input.

## References

[Faithful Chain-of-Thought Reasoning](https://arxiv.org/abs/2301.13379)
