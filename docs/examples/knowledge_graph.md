---
title: Visualize a knowledge graph
description: Extract relationships with Instructor, deduplicate them and label a Graphviz diagram.
---

# Visualizing knowledge graphs

For a compact diagram, ask the model for relationships. Each
relationship gives you two nodes and an edge. Your code can assign
the node IDs, remove duplicate edges and build the diagram locally.

## Defining the structures

A frozen Pydantic model can be used as a dictionary key. Here, two
relationships are equal when their source, label and target match.
The order matters. `Mina teaches Omar` and `Omar teaches Mina`
are different edges.

## Generating knowledge graphs

Install `instructor[openai,graphviz]` and set `OPENAI_API_KEY`.

```python
import instructor
from graphviz import Digraph, escape
from pydantic import BaseModel


class Edge(BaseModel, frozen=True):
    source: str
    label: str
    target: str


class KnowledgeGraph(BaseModel):
    edges: list[Edge]


def draw(edges: list[Edge]) -> Digraph:
    dot = Digraph()
    ids: dict[str, str] = {}
    for edge in dict.fromkeys(edges):
        for name in (edge.source, edge.target):
            if name not in ids:
                ids[name] = str(len(ids))
                dot.node(ids[name], label=escape(name))
        dot.edge(ids[edge.source], ids[edge.target], label=escape(edge.label))
    return dot


if __name__ == "__main__":
    client = instructor.from_provider("openai/gpt-6-luna")
    graph = client.create(
        response_model=KnowledgeGraph,
        messages=[
            {"role": "system", "content": "Extract the relationships in the text."},
            {"role": "user", "content": "Mina teaches Omar. Omar studies physics."},
        ],
    )
    print(draw(graph.edges).source)
```

## Visualizing the graph

The script prints DOT source. Numeric node IDs keep punctuation in
names out of the graph syntax. `graphviz.escape` marks the text as
a literal label even if it looks like markup.

To render an image, install the [Graphviz executable](https://graphviz.org/download/)
and use `draw(graph.edges).render("relationships.gv", format="png")`
instead of printing. A larger graph can look like this.

![Knowledge graph of concepts and their relationships](knowledge_graph.png)

## Iterative updates

For another passage, reuse the client and combine the two edge lists
with `draw(first.edges + second.edges)`. Each distinct edge appears
once in the order it was first seen. You don't need to send the
existing graph back to the model.

Exact names can conflate two people or split one person into several
nodes. For those cases, assign stable IDs after
[resolving the entities](entity_resolution.md). To include isolated
nodes, define [nodes and edges separately](building_knowledge_graphs.md).
