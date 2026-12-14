"""Parse and print a directory tree without accessing the filesystem."""

from __future__ import annotations

from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

import instructor


class Node(BaseModel):
    name: str = Field(pattern=r"^[^/\\\x00]+$")
    node_type: Literal["file", "folder"]
    children: list[Node] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_node(self) -> Self:
        if self.name in (".", "..") or (self.node_type == "file" and self.children):
            raise ValueError("Use one name per node and put children only in folders")
        return self

    def print_paths(self, parent_path: str = "") -> None:
        path = f"{parent_path}/{self.name}" if parent_path else self.name
        print(path, self.node_type)
        for child in self.children:
            child.print_paths(path)


class DirectoryTree(BaseModel):
    root: Node

    def print_paths(self) -> None:
        self.root.print_paths()


def parse_tree_to_filesystem(data: str) -> DirectoryTree:
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        return client.create(DirectoryTree, [{"role": "user", "content": data}])


if __name__ == "__main__":
    parse_tree_to_filesystem(
        "root contains a README and a docs folder with index.md"
    ).print_paths()
