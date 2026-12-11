---
title: Build a graph from text
description: Extract named nodes and relationships and reject edges that refer to missing nodes.
---

# Building knowledge graphs from textual data

An entity may appear in the source without a relationship to anything
else. Ask for nodes and edges separately to keep those entities.
Validate the IDs before traversing the graph.

Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel, model_validator


class Node(BaseModel):
    id: int
    label: str


class Edge(BaseModel):
    source: int
    target: int
    label: str


class KnowledgeGraph(BaseModel):
    nodes: list[Node]
    edges: list[Edge]

    @model_validator(mode="after")
    def check_references(self) -> "KnowledgeGraph":
        ids = {node.id for node in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("Assign each node a unique ID")
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids:
                raise ValueError("Use node IDs for the source and target")
        return self


client = instructor.from_provider("openai/gpt-6-luna")
graph = client.create(
    response_model=KnowledgeGraph,
    messages=[
        {
            "role": "system",
            "content": "List every person. Add only relationships stated in the text.",
        },
        {"role": "user", "content": "Mina teaches Omar. Jo also attended."},
    ],
)
print(graph.model_dump_json(indent=2))
```

Jo can appear as a node without an edge. The checks guarantee that
the IDs agree. Review the labels and relationships against the source.

See [visualizing relationships](knowledge_graph.md) for a simpler
edge-only schema, or [entity resolution](entity_resolution.md) for
source quotes and dependencies.
