---
title: Map dependencies in a legal document
description: Extract entities with source quotes, validate references and render their dependencies in Graphviz.
---

# Entity resolution and visualization for legal documents

A due date may depend on a delivery date elsewhere in a contract. Ask the
model for both dates, the supporting quotes and the dependency. Keep the
original wording next to each resolved value so a reviewer can check it.

## Defining the data structures

Each entity has a unique integer ID. The document validator checks that
every dependency refers to an entity in the same response. Check the quotes
and the interpretation against the contract before relying on them.

## Entity extraction and resolution

Install `instructor[openai,graphviz]` and set `OPENAI_API_KEY`. To render
an image, install the [Graphviz executable](https://graphviz.org/download/)
as well. The example sends a fictional contract to OpenAI.

```python
from html import escape

import instructor
from graphviz import Digraph
from pydantic import BaseModel, model_validator


class Property(BaseModel):
    key: str
    value: str
    resolved_absolute_value: str


class Entity(BaseModel):
    id: int
    entity_title: str
    subquote_string: list[str]
    properties: list[Property]
    dependencies: list[int]


class DocumentExtraction(BaseModel):
    entities: list[Entity]

    @model_validator(mode="after")
    def check_references(self) -> "DocumentExtraction":
        ids = {e.id for e in self.entities}
        if len(ids) != len(self.entities):
            raise ValueError("Give each entity a unique ID")
        for entity in self.entities:
            if not ids.issuperset(entity.dependencies):
                raise ValueError("Use only IDs from this document as dependencies")
        return self


def generate_html_label(entity: Entity) -> str:
    rows = "".join(
        f"<tr><td>{escape(p.key)}</td><td>{escape(p.resolved_absolute_value)}</td></tr>"
        for p in entity.properties
    )
    return (
        '<<table border="0" cellborder="1" cellspacing="0">'
        f'<tr><td colspan="2">{escape(entity.entity_title)}</td></tr>'
        f"{rows}</table>>"
    )


def generate_graph(data: DocumentExtraction) -> Digraph:
    dot = Digraph(node_attr={"shape": "plaintext"})
    for entity in data.entities:
        dot.node(str(entity.id), generate_html_label(entity))
        for dependency in entity.dependencies:
            dot.edge(str(entity.id), str(dependency))
    return dot


if __name__ == "__main__":
    contract = (
        "R&D delivered the software on January 1, 2025. "
        "Final payment is due 30 days after delivery."
    )
    client = instructor.from_provider("openai/gpt-6-luna")
    data = client.create(
        response_model=DocumentExtraction,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract events and dates. Quote the source of each event. "
                    "Resolve relative dates and list the IDs each event depends on."
                ),
            },
            {"role": "user", "content": contract},
        ],
    )
    print(generate_graph(data).source)
```

## Graph visualization

Graphviz treats a table label as markup. Escape each piece of model text
before inserting it into a cell. For example, `R&D <Europe>` needs to appear
as `R&amp;D &lt;Europe&gt;` in the label source.

## Execution

The script prints the graph in DOT format. To write an SVG, replace the
final line with `generate_graph(data).render("contract.gv", format="svg")`.
An arrow points from an event to the event it depends on.

![Example graph of dependencies in a longer contract](entity_resolution.png)

## See also

- [Build knowledge graphs](building_knowledge_graphs.md)
- [Validate source quotes](exact_citations.md)
- [Segment a document](document_segmentation.md)
