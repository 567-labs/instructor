from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, AsyncIterable, Generator, Iterable
from types import GenericAlias
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast, get_args, get_origin

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model

from instructor._types import TypeForm
from instructor.v2.core.utils import UNION_ORIGINS, is_model
from instructor.v2.dsl import _stream
from instructor.v2.dsl._stream import _ToolCallStart
from instructor.v2.dsl.simple_type import unwrap_adapter

_TASK_BOUNDARY = re.compile(r"[,\[\]{}\\]")
_TASKS_PREFIX = re.compile(r'\{\s*"tasks"\s*:\s*\[')


class _TaskObjects:
    """Scan bare objects or items of a tasks array across arbitrary chunk boundaries."""

    def __init__(self, *, unwrap_tasks: bool = True, depth: int = 0, require_closed_list: bool = False) -> None:
        self.require_closed_list = require_closed_list
        self.unwrap_tasks = unwrap_tasks
        self.depth = depth
        self.wrapper = 0
        self.in_array = self.may_unwrap = False
        self.quoted = self.escaped = False
        self.buffer: list[str] = []

    def feed(self, chunk: str) -> Iterable[tuple[str, int]]:
        if isinstance(chunk, _ToolCallStart):
            self.finish()
            self.in_array = self.quoted = self.escaped = False
            self.wrapper = 0
            self.buffer.clear()
        if not chunk:
            return ()
        # A trailing backslash consumes the first character of the next nonempty chunk.
        pos = 1 if self.escaped else 0
        self.escaped = False
        # Ordinary string fragments need no scanner or generator allocation.
        if "\\" not in chunk and (
            self.quoted
            and '"' not in chunk
            or not ("{" in chunk or "}" in chunk or "[" in chunk or "]" in chunk or "," in chunk)
        ):
            if '"' in chunk and chunk.count('"', pos) % 2:
                self.quoted = not self.quoted
            if self.depth or self.in_array:
                self.buffer.append(chunk)
            return ()
        return self._scan(chunk, pos)

    def _boundaries(self, chunk: str, pos: int) -> Generator[int]:
        """Yield unquoted delimiters. An escape can span two chunks."""
        while match := _TASK_BOUNDARY.search(chunk, pos):
            i = match.start()
            if chunk.count('"', pos, i) % 2:
                self.quoted = not self.quoted
            pos = i + 1
            if not self.quoted:
                yield i
            elif chunk[i] == "\\":
                self.escaped = pos == len(chunk)
                pos += 1
        if chunk.count('"', pos) % 2:
            self.quoted = not self.quoted

    def _open(self, chunk: str, start: int, i: int) -> int:
        array = chunk[i] == "["
        if array and self.depth == 1 and self.may_unwrap:
            self.may_unwrap = False
            if _TASKS_PREFIX.fullmatch("".join(self.buffer) + chunk[start : i + 1]):
                self.depth, self.wrapper = 0, 1
        if not self.depth:
            self.buffer.clear()
            if array and not self.in_array:
                self.in_array = True
                return i + 1
            start = i
            self.may_unwrap = self.unwrap_tasks and not self.in_array
        self.depth += 1
        return start

    def _scan(self, chunk: str, pos: int) -> Generator[tuple[str, int]]:
        start = 0
        for i in self._boundaries(chunk, pos):
            c, pos = chunk[i], i + 1
            if self.wrapper and not self.in_array:
                # Sibling fields after the tasks array are not tasks.
                self.wrapper += (c in "{[") - (c in "}]")
            elif self.in_array and not self.depth and c in ",]":
                # Numbers, strings and other scalars need a separator to be unambiguous.
                self.buffer.append(chunk[start:i])
                scalar = "".join(self.buffer).strip()
                self.buffer.clear()
                if scalar and self.unwrap_tasks:
                    yield scalar, i
                self.in_array = c != "]"
                start = pos
            elif c in "{[":
                start = self._open(chunk, start, i)
            elif c in "}]" and self.depth:
                self.depth -= 1
                if not self.depth:
                    self.buffer.append(chunk[start:pos])
                    yield "".join(self.buffer), pos
                    self.buffer.clear()
                    start = pos
        if start < len(chunk) and (self.depth or self.in_array):
            self.buffer.append(chunk[start:])

    def finish(self) -> None:
        # Providers can signal a normal stop between items. Raw consumers
        # can also require a syntactically closed outer list.
        if (
            self.depth
            or any(part.strip() for part in self.buffer)
            or self.require_closed_list
            and (self.wrapper or self.in_array)
        ):
            from instructor.v2.core.errors import IncompleteOutputException

            raise IncompleteOutputException(message="The stream ended inside an unfinished item or list.")


T = TypeVar("T")


class IterableBase(_stream.Extract[T]):
    _parser_name = "tasks_from_chunks"
    task_type: ClassVar[TypeForm[Any] | None] = None
    _adapter: ClassVar[TypeAdapter[Any] | None] = None

    @classmethod
    async def tasks_from_task_list_chunks_async(
        cls, json_chunks: AsyncIterable[str], **kwargs: Any
    ) -> AsyncGenerator[T]:
        """Process streaming chunks that contain a full tasks list."""

        async for chunk in json_chunks:
            for item in cls.tasks_from_task_list_chunks((chunk,), **kwargs):
                yield item

    @classmethod
    def tasks_from_task_list_chunks(cls, json_chunks: Iterable[str], **kwargs: Any) -> Generator[T]:
        """Process streaming chunks that contain a full tasks list."""
        for chunk in json_chunks:
            if chunk:
                for item in json.loads(chunk)["tasks"] or ():
                    yield cls.extract_cls_task_type(json.dumps(item), **kwargs)

    @classmethod
    def tasks_from_chunks(
        cls, json_chunks: Iterable[str], *, require_closed_list: bool = False, **kwargs: Any
    ) -> Generator[T]:
        scanner = _TaskObjects(require_closed_list=require_closed_list)
        for chunk in json_chunks:
            for task_json, _ in scanner.feed(chunk):
                yield cls.extract_cls_task_type(task_json, **kwargs)
        scanner.finish()

    @classmethod
    async def tasks_from_chunks_async(
        cls, json_chunks: AsyncIterable[str], *, require_closed_list: bool = False, **kwargs: Any
    ) -> AsyncGenerator[T]:
        scanner = _TaskObjects(require_closed_list=require_closed_list)
        async for chunk in json_chunks:
            for task_json, _ in scanner.feed(chunk):
                yield cls.extract_cls_task_type(task_json, **kwargs)
        scanner.finish()

    @classmethod
    def extract_cls_task_type(cls, task_json: str, **kwargs: Any) -> T:
        task = cls.task_type
        assert task is not None
        if cls._adapter is not None:
            return cls._adapter.validate_json(task_json, **kwargs)
        if isinstance(task, type):
            return unwrap_adapter(task.model_validate_json(task_json, **kwargs))
        # Try the declared model order for either spelling of a union.
        for member in get_args(task):
            try:
                return unwrap_adapter(member.model_validate_json(task_json, **kwargs))
            except ValidationError:
                continue
        raise ValueError(f"Failed to extract task type for {task}")

    @staticmethod
    def get_object(s: str, stack: int) -> tuple[str | None, str]:
        scanner = _TaskObjects(unwrap_tasks=False, depth=stack)
        for _, end in scanner.feed(s):
            return s[s.find("{") : end], s[end:].removeprefix(",")
        return None, s


if TYPE_CHECKING:

    class _Items(BaseModel, IterableBase[T], Generic[T]):
        tasks: list[T]
else:
    _Items = IterableBase


def IterableModel(
    subtask_class: TypeForm[T], name: str | None = None, description: str | None = None
) -> type[_Items[T]]:
    """Build a response schema for a stream of individually validated tasks."""
    from instructor.v2.core.function_calls import ResponseSchema

    members = get_args(subtask_class) if get_origin(subtask_class) in UNION_ORIGINS else (subtask_class,)
    if name is None:
        name = "Or".join(getattr(member, "__name__", None) or str(member) for member in members)
    if description is None:
        description = f"Correct segmentation of `{name}` tasks"
    field = Field(default_factory=list, repr=False, description=f"Correctly segmented list of `{name}` tasks")
    model = create_model(
        f"Iterable{name}",
        __base__=cast(tuple[type[BaseModel], ...], (ResponseSchema, IterableBase)),
        __doc__=description,
        tasks=(GenericAlias(list, subtask_class), field),
    )
    items = cast("type[_Items[T]]", model)
    items.task_type = subtask_class
    # Annotated proxies model methods. Use its own schema to retain validators and discriminators.
    if not all(map(is_model, members)):
        items._adapter = TypeAdapter(subtask_class)
    return items
