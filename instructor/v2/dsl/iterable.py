from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from dataclasses import dataclass, field
from types import GenericAlias
from typing import TYPE_CHECKING, Any, ClassVar, ForwardRef, Generic, TypeVar, cast, get_args, get_origin

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model
from pydantic_core import SchemaValidator, core_schema

from instructor._types import TypeForm
from instructor.v2.core.json import _Delimiters
from instructor.v2.core.utils import UNION_ORIGINS, _per_revision, is_model
from instructor.v2.dsl import _stream
from instructor.v2.dsl._stream import _ToolCallStart
from instructor.v2.dsl.simple_type import AdapterBase, unwrap_adapter

_FRAME_LIMIT = 65_536
_TASKS_FRAME = re.compile(r'\{\s*"tasks"\s*:\s*(\[.*\])\}', re.DOTALL)
_MODEL_VALIDATE_JSON = BaseModel.model_validate_json.__func__


def _standard_json(task: type[BaseModel]) -> bool:
    parse = getattr(task.model_validate_json, "__func__", None)
    return parse is _MODEL_VALIDATE_JSON and isinstance(task.__pydantic_validator__, SchemaValidator)


def _record_list(model: type[BaseModel]) -> SchemaValidator | None:
    """Only batch records whose validation cannot invoke application code."""
    schema = model.__pydantic_core_schema__
    if schema["type"] != "model" or schema.get("custom_init") or schema.get("post_init"):
        return None
    fields = schema["schema"]
    if fields["type"] != "model-fields" or fields.get("extras_schema") or fields.get("extras_keys_schema"):
        return None
    scalars = {"str", "bool", "float", "int", "bytes"}
    if any(field["schema"]["type"] not in scalars for field in fields["fields"].values()):
        return None
    return SchemaValidator(core_schema.list_schema(schema, fail_fast=True, max_length=256))


def _records(task: type[BaseModel], chunk: str, options: dict[str, Any]) -> list[Any] | None:
    if match := _TASKS_FRAME.fullmatch(chunk):
        chunk = match[1]
    if chunk[0] != "[" or not _standard_json(task) or task.__new__ is not object.__new__ or hasattr(task, "__del__"):
        return None
    validator = _per_revision(task, _record_list)
    if validator is None:
        return None
    try:
        return validator.validate_json(chunk, **options)
    except ValidationError:
        # The incremental parser must yield earlier records and report the original item error.
        return None


T = TypeVar("T")


@dataclass(slots=True)
class _Scanner(_Delimiters, Generic[T]):
    """Scan bare objects or items of a tasks array across arbitrary chunk boundaries."""

    item: Callable[[str, int], T]
    frame: Callable[[str], list[T] | None] | None = None
    unwrap_tasks: bool = True
    require_closed_list: bool = False
    depth: int = 0  # Open containers in the current item, excluding its surrounding array.
    wrapper: int = 0
    in_array: bool = False
    member: int = 0  # Index in buffer of the current top-level object's key.
    buffer: list[str] = field(default_factory=list)

    def feed(self, chunk: str) -> Iterable[T]:
        if type(chunk) is not str:
            return self._frame(chunk)
        match len(chunk):
            case _ if self.quoted and chunk and '"' not in chunk and "\\" not in chunk:
                self.escaped = False
            case 1 if chunk in "{}[],":
                return self._scan(chunk, (0,))
            case 1:
                self._quote(chunk)
            case _:
                return self._frame(chunk)
        if self.depth or self.in_array:
            self.buffer.append(chunk)
        return ()

    def _frame(self, chunk: str) -> Iterable[T]:
        if isinstance(chunk, _ToolCallStart):
            self.finish()
            self.in_array = self.quoted = self.escaped = False
            self.wrapper = 0
            self.buffer.clear()
        if not chunk:
            return ()
        idle = not (self.depth or self.in_array or self.wrapper or self.quoted)
        complete = idle and len(chunk) <= _FRAME_LIMIT and chunk.endswith(("]}", "]"))
        if complete and self.frame and (records := self.frame(chunk)) is not None:
            return records
        return self._scan(chunk, self._boundaries(chunk))

    def _field(self, chunk: str, start: int, i: int) -> int:
        """Track the current key of a top-level object, including escaped spellings."""
        if chunk[i] == ",":
            self.buffer.append(chunk[start:i])
            self.member = len(self.buffer)
            return i
        prefix = "".join(self.buffer[self.member :]) + chunk[start:i]
        key, colon, gap = prefix[1:].rpartition(":")
        if colon and not gap.strip() and json.loads(key) == "tasks":
            self.wrapper, self.depth, self.in_array = 1, 0, True
            self.buffer.clear()
            return i + 1
        self.depth += 1
        return start

    def _advance(self, chunk: str, start: int, i: int) -> int:
        c = chunk[i]
        if self.depth == 1 and not self.in_array and self.unwrap_tasks and c in "[,":
            return self._field(chunk, start, i)
        change = (c in "{[") - (c in "}]")
        if self.depth:
            self.depth += change
        elif self.wrapper and not self.in_array:
            self.wrapper += change  # Sibling fields after the tasks array are not tasks.
        elif change == 1:
            self.member = 0
            self.in_array = c == "["
            self.depth = int(c == "{")
            return i + self.in_array  # "[" surrounds the items. "{" starts one.
        return start

    def _take(self, text: str, end: int, scalar: bool = False) -> tuple[T, ...]:
        if self.buffer:
            self.buffer.append(text)
            text = "".join(self.buffer)
            self.buffer.clear()
        if not scalar or self.unwrap_tasks and (text := text.strip()):
            return (self.item(text, end),)
        return ()

    def _scan(self, chunk: str, edges: Iterable[int]) -> Generator[T]:
        start = 0
        for i in edges:
            c = chunk[i]
            between = self.in_array and not self.depth
            match c:
                case "{" | "[" if between:
                    self.depth = 1
                    self.buffer.clear()
                    start = i
                case "}" | "]" if self.depth == 1:
                    self.depth = 0
                    yield from self._take(chunk[start : i + 1], i + 1)
                    start = i + 1
                case "," | "]" if between:
                    self.in_array = c == ","
                    yield from self._take(chunk[start:i], i, scalar=True)
                    start = i + 1
                case _:
                    start = self._advance(chunk, start, i)
        if self.depth or self.in_array:
            self.buffer.append(chunk[start:])

    def finish(self) -> tuple[()]:
        # Providers can stop between items. Raw callers may require a closed list.
        open_list = self.require_closed_list and (self.wrapper or self.in_array)
        if self.depth or open_list or any(part.strip() for part in self.buffer):
            from instructor.v2.core.errors import IncompleteOutputException

            raise IncompleteOutputException(message="The stream ended inside an unfinished item or list.")
        return ()


class _TaskObjects(_Scanner[tuple[str, int]]):
    def __init__(self, **options: Any) -> None:
        super().__init__(lambda item, end: (item, end), **options)


def _frames(chunks: Iterable[str]) -> Iterable[str]:
    """Coalesce bounded, already buffered text without advancing a live iterator."""
    if type(chunks) is str:
        return (chunks,)
    if type(chunks) is not list and type(chunks) is not tuple:
        return chunks
    # String subclasses can mark the start of another tool call.
    if 1 < len(chunks) <= _FRAME_LIMIT and set(map(type, chunks)) == {str} and sum(map(len, chunks)) <= _FRAME_LIMIT:
        return ("".join(chunks),)
    return chunks


class IterableBase(_stream.Extract[T]):
    _parser_name = "tasks_from_chunks"
    task_type: ClassVar[TypeForm[Any] | None] = None
    _adapter: ClassVar[TypeAdapter[Any] | None] = None

    @classmethod
    def _reader(cls, options: dict[str, Any], require_closed_list: bool) -> _Scanner[T]:
        task = cls.task_type
        read = cls.extract_cls_task_type
        if (
            is_model(task)
            and AdapterBase not in task.__mro__
            and not cls._adapter
            and getattr(read, "__func__", None) is IterableBase.extract_cls_task_type.__func__
            and options.keys() <= {"strict", "context"}
        ):
            if _standard_json(task):
                strict, context = options.get("strict"), options.get("context")
                # Look up the validator per item so a model rebuild still takes effect.
                return _Scanner(
                    lambda part, _: task.__pydantic_validator__.validate_json(part, strict=strict, context=context),
                    lambda chunk: _records(task, chunk, options),
                    require_closed_list=require_closed_list,
                )
            read = cast(Callable[..., T], task.model_validate_json)
        return _Scanner(lambda part, _: read(part, **options), require_closed_list=require_closed_list)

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
        for chunk in filter(None, json_chunks):
            for item in json.loads(chunk)["tasks"] or ():
                yield cls.extract_cls_task_type(json.dumps(item), **kwargs)

    @classmethod
    def tasks_from_chunks(
        cls, json_chunks: Iterable[str], *, require_closed_list: bool = False, **kwargs: Any
    ) -> Generator[T]:
        scanner = cls._reader(kwargs, require_closed_list)
        yield from _stream.decode(_frames(json_chunks), scanner)

    @classmethod
    async def tasks_from_chunks_async(
        cls, json_chunks: AsyncIterable[str], *, require_closed_list: bool = False, **kwargs: Any
    ) -> AsyncGenerator[T]:
        async for item in _stream.decode_async(json_chunks, cls._reader(kwargs, require_closed_list)):
            yield item

    @classmethod
    def extract_cls_task_type(cls, task_json: str, **kwargs: Any) -> T:
        task = cls.task_type
        assert task is not None
        if cls._adapter is not None:
            return cls._adapter.validate_json(task_json, **kwargs)
        if isinstance(task, type):
            return unwrap_adapter(task.model_validate_json(task_json, **kwargs))
        if isinstance(task, (str, ForwardRef)):
            # Only the rebuilt model knows the namespace of an originally unresolved task.
            json.loads(task_json)  # Require one complete value before embedding it.
            wrapper = cast("type[_Items[T]]", cls)
            return wrapper.model_validate_json('{"tasks":[' + task_json + "]}", **kwargs).tasks[0]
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
    collection = cast("TypeForm[list[T]]", GenericAlias(list, subtask_class))
    tasks = Field(default_factory=list, repr=False, description=f"Correctly segmented list of `{name}` tasks")
    model = create_model(
        f"Iterable{name}",
        __base__=cast(tuple[type[BaseModel], ...], (ResponseSchema, IterableBase)),
        __doc__=description,
        tasks=(collection, tasks),
    )
    items = cast("type[_Items[T]]", model)
    items.task_type = subtask_class
    # Annotated proxies model methods. Use its own schema to retain validators and discriminators.
    if not isinstance(subtask_class, (str, ForwardRef)) and not all(map(is_model, members)):
        items._adapter = TypeAdapter(subtask_class)
    return items
