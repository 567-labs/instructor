"""Bounded JSON extraction from prose, Markdown and streamed chunks."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Generator, Iterable
from dataclasses import dataclass, field
from itertools import chain

from instructor.v2.dsl import _stream

MAX_JSON_EXTRACTION_CHARS = 1024 * 1024
MAX_JSON_DEPTH = 128
# Every delimiter is a separate token. Other runs cannot change nesting or quoting.
_JSON_RUNS = re.compile(r'[^"\\`{}\[\]]+|.', re.DOTALL)
# A backslash only affects quote parity before a quote, another slash, or the end of a chunk.
_BOUNDARY = re.compile(r'[,\[\]{}]|\\(?:["\\]|\Z)')
_JSON_START = re.compile(r"[\[{]")
_CHILD_OBJECT = re.compile(r":\s*\{")
_CONTAINER_ENDS = {"{": "}", "[": "]"}

_DECODE = json.JSONDecoder().raw_decode
# Retain every child container, even under duplicate object keys.
_SHAPE = json.JSONDecoder(object_pairs_hook=lambda pairs: [v for _, v in pairs if type(v) is list]).raw_decode


def extract_json_from_codeblock(content: str) -> str:
    """Select the last complete span so a quoted example cannot override the final answer."""
    return _last_json_span(content) or content


def _checked_size(size: int) -> int:
    if size > MAX_JSON_EXTRACTION_CHARS:
        raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
    return size


def _check_depth(depth: int) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ValueError("JSON extraction nesting exceeds the 128 level limit")


def _decode_nested(content: str, index: int) -> tuple[object, int]:
    try:
        value, end = _SHAPE(content, index)
    except RecursionError as exc:
        raise ValueError("JSON extraction nesting limit exceeded") from exc
    pending = [(value, 1)]
    while pending:
        node, depth = pending.pop()
        _check_depth(depth)
        pending.extend((child, depth + 1) for child in node if isinstance(child, list))
    return value, end


def _may_be_deep(content: str) -> bool:
    # Level 129 is an array, a child of an array, or an object after a colon.
    if len(content) <= 2 * MAX_JSON_DEPTH:
        return False
    start = MAX_JSON_DEPTH - 1
    return content.find("[", start) >= 0 or _CHILD_OBJECT.search(content, start, content.rfind("{") + 1) is not None


def _last_json_span(content: str) -> str | None:
    size = _checked_size(len(content))
    decode = _decode_nested if _may_be_deep(content) else _DECODE
    last = None
    position = 0
    # Failed decodes may inspect the entire remaining suffix. Charging that and
    # every successful span bounds recovery work linearly, even in malformed prose.
    remaining_work = 16 * size
    while match := _JSON_START.search(content, position):
        index = match.start()
        if remaining_work < size - index:
            raise ValueError("JSON extraction malformed-input work limit exceeded")
        try:
            _, end = decode(content, index)
        except json.JSONDecodeError:
            remaining_work -= size - index
            position = index + 1
            continue
        remaining_work -= end - index
        last = content[index:end]
        position = end
    return last


@dataclass(slots=True, kw_only=True)
class _Delimiters:
    quoted: bool = False
    escaped: bool = False

    def _quote(self, token: str) -> None:
        if token == '"' and not self.escaped:
            self.quoted = not self.quoted
        self.escaped = token == "\\" and self.quoted and not self.escaped

    def _boundaries(self, chunk: str) -> Generator[int]:
        """Yield unquoted delimiters. An escape can span two chunks."""
        pos = int(self.escaped)
        self.escaped = False
        for match in _BOUNDARY.finditer(chunk, pos):
            i = match.start()
            self.quoted ^= chunk.count('"', pos, i) % 2 == 1
            pos = i + 1
            if not self.quoted:
                yield i
            elif chunk[i] == "\\":
                self.escaped = pos == len(chunk)
                pos += 1
        self.quoted ^= chunk.count('"', pos) % 2 == 1


class _FencedRecord(_Delimiters):
    """Emit a single optionally fenced record as it arrives."""

    fenced: bool | None = None
    depth = 0

    def feed(self, part: str) -> str | None:
        if self.fenced is None and (first := part.lstrip()):
            self.fenced = first.startswith("`")
        if not self.fenced:
            return part
        match self.depth:
            case -1:
                return None
            case 0 if start := _JSON_START.search(part):
                part = part[start.start() :]
            case 0:
                return None
        return part[: self._end(part)]

    def _end(self, part: str) -> int | None:
        for i in self._boundaries(part):
            self.depth += (part[i] in "{[") - (part[i] in "}]")
            if not self.depth:
                self.depth = -1  # Ignore the closing fence even if it arrives in another event.
                return i + 1
        return None


@dataclass(slots=True)
class _JSONStream(_Delimiters):
    """Select the final object or emit complete candidates while respecting Markdown fences."""

    single_model: bool
    prefer_fenced: bool
    group_candidates: bool
    in_fence: bool | None = None  # None until the first fence.
    ticks: int = 0
    size: int = 0
    stack: list[str] = field(default_factory=list)
    buffer: list[str] = field(default_factory=list)
    deferred: list[Iterable[str]] = field(default_factory=list)
    fallback: str | None = ""  # A valid candidate disables malformed-input recovery.

    def feed(self, chunk: str) -> Iterable[str]:
        self.size = _checked_size(self.size + len(chunk))
        if not chunk:
            return ()
        if self.single_model or (self.quoted and '"' not in chunk and "\\" not in chunk):
            self.escaped = False
            self.buffer.append(chunk)
            return ()
        return self._scan(chunk)

    def _scan(self, chunk: str) -> Generator[str]:
        tokens = chunk if len(chunk) < 64 else (m[0] for m in _JSON_RUNS.finditer(chunk))
        for char in tokens:
            if self.quoted:
                self.buffer.append(char)
                self._quote(char)
            elif char == "`":
                yield from self._tick()
            elif self._closes_record(char):
                yield from self._candidate()

    def _closes_record(self, char: str) -> bool:
        self.ticks = 0
        if not self.stack and (char not in _CONTAINER_ENDS or self.prefer_fenced and self.in_fence is False):
            return False
        self.buffer.append(char)
        self.quoted = char == '"'
        if end := _CONTAINER_ENDS.get(char):
            self.stack.append(end)
            _check_depth(len(self.stack))
        elif char == self.stack[-1]:
            self.stack.pop()
        return not self.stack

    def _tick(self) -> Generator[str]:
        self.ticks += 1
        if self.ticks < 3:
            return
        if self.in_fence and self.buffer:
            yield from "".join(self.buffer)
        if self.prefer_fenced and self.in_fence is None:
            self.deferred.clear()
            self.fallback = ""
        self.in_fence = not self.in_fence
        self.ticks = 0
        self.stack.clear()
        self.buffer.clear()

    def _candidate(self) -> Iterable[str]:
        text = "".join(self.buffer)
        self.buffer.clear()
        try:
            json.loads(text)
        except ValueError:
            if self.fallback is not None:
                self.fallback = text
            return ()
        self.fallback = None
        # Public extraction yields characters. Iterable parsing can consume the whole record.
        parts = (text,) if self.group_candidates else text
        if self.in_fence or not self.prefer_fenced:
            return parts
        self.deferred.append(parts)
        return ()

    def finish(self) -> Iterable[str]:
        content = "".join(self.buffer)
        if not self.single_model:
            return chain(chain.from_iterable(self.deferred), content or self.fallback or "")
        span = _last_json_span(content)
        if span is None:
            return extract_json_from_stream(self.buffer)
        # Keep the original snapshot boundaries for an unambiguous answer.
        return self.buffer if span == content.strip() else (span,)


def extract_json_from_stream(
    chunks: Iterable[str], *, single_model: bool = False, prefer_fenced: bool = True, _group_candidates: bool = False
) -> Generator[str]:
    """Prefer fenced Markdown output; set prefer_fenced=False for eager bare JSON."""
    return _stream.decode(chunks, _JSONStream(single_model, prefer_fenced, _group_candidates))


def extract_json_from_stream_async(
    chunks: AsyncGenerator[str],
    *,
    single_model: bool = False,
    prefer_fenced: bool = True,
    _group_candidates: bool = False,
) -> AsyncGenerator[str]:
    """Asynchronous counterpart of extract_json_from_stream."""
    return _stream.decode_async(chunks, _JSONStream(single_model, prefer_fenced, _group_candidates))
