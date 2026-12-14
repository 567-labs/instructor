"""Plan work in dependency order. Adapted from Jan Philipp Harries's example."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from graphlib import TopologicalSorter
from typing import TypeVar

from anyio import create_task_group
from openai import OpenAI
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

import instructor

T = TypeVar("T")


class Task(BaseModel, frozen=True):
    id: int
    task: str
    subtasks: tuple[int, ...] = Field(default=(), description="IDs of prerequisites")


class TaskPlan(BaseModel, frozen=True):
    task_graph: tuple[Task, ...] = Field(min_length=1, max_length=64)

    def _sorter(self) -> TopologicalSorter[int]:
        edges = {task.id: task.subtasks for task in self.task_graph}
        if len(edges) != len(self.task_graph):
            raise ValueError("Task IDs must be unique")
        if any(dep not in edges for refs in edges.values() for dep in refs):
            raise ValueError("Every dependency must refer to a task in this plan")
        graph = TopologicalSorter(edges)
        graph.prepare()
        return graph

    @model_validator(mode="after")
    def check_dependencies(self) -> Self:
        self._sorter()
        return self

    def stages(self) -> Iterator[tuple[Task, ...]]:
        tasks = {item.id: item for item in self.task_graph}
        graph = self._sorter()
        while graph.is_active():
            ready = graph.get_ready()
            yield tuple(tasks[i] for i in ready)
            graph.done(*ready)

    async def execute(
        self, solve: Callable[[Task, dict[int, T]], Awaitable[T]]
    ) -> dict[int, T]:
        results: dict[int, T] = {}

        async def run(task: Task) -> None:
            deps = {parent: results[parent] for parent in task.subtasks}
            results[task.id] = await solve(task, deps)

        for stage in self.stages():
            async with create_task_group() as group:
                for task in stage:
                    group.start_soon(run, task)
        return results


def task_planner(question: str) -> TaskPlan:
    with OpenAI() as sdk:
        return instructor.from_openai(sdk).create(
            model="gpt-6-luna",
            response_model=TaskPlan,
            messages=[
                {
                    "role": "system",
                    "content": "Break the question into tasks. Give each a unique ID and list its prerequisites. Include a task that combines the results. Reuse shared prerequisites.",
                },
                {"role": "user", "content": question},
            ],
        )


if __name__ == "__main__":
    plan = task_planner("Compare the populations of London and Tokyo.")
    for stage in plan.stages():
        print([task.task for task in stage])
