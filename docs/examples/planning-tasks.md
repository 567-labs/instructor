---
title: Plan tasks with validated dependencies
description: Validate generated tasks with Pydantic and execute each prerequisite once in dependency order.
---

# Plan tasks with validated dependencies

Suppose two comparisons both need the population of the same city. Give
the lookup a single ID and have both comparisons refer to it. A recursive
walk from each comparison could repeat that lookup.

The [runnable example](https://github.com/567-labs/instructor/blob/main/examples/task_planner/task_planner_topological_sort.py)
checks the plan during Pydantic validation. An empty plan, duplicate ID,
missing dependency or cycle raises a validation error. Instructor can
[retry](../concepts/retrying.md) with the error. The example caps a plan at
64 tasks.

```python
--8<-- "examples/task_planner/task_planner_topological_sort.py"
```

## From a plan to results

Install `instructor[openai]` and set `OPENAI_API_KEY` to generate and print
a plan. Inspect it before deciding whether to run it. The example never
executes model-generated commands.

Supply a trusted asynchronous function to `await plan.execute(solve)`.
It receives one task and a dictionary of results for that task's direct
prerequisites. A successful run returns a result for each ID. Independent
tasks in the same stage run concurrently. If a task fails, the AnyIO task
group cancels its peers and waits for them to exit. Later stages do not run.
The application remains responsible for any external side effects.

Python's [`TopologicalSorter`](https://docs.python.org/3/library/graphlib.html)
releases a node when its prerequisites are done. It automatically adds
unknown prerequisites as nodes, so this example checks the IDs before
constructing the graph.
