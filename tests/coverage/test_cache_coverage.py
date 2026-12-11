from __future__ import annotations

import json
from contextlib import closing
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st

import instructor
from instructor.cache import AutoCache, DiskCache, load_cached_response, make_cache_key, store_cached_response
from instructor.cache._disk import InlineDisk, UnsafeCacheEntry
from tests.coverage._openai import chat_completion
from tests.coverage._streams import resolve
from tests.v2._answers import User


@given(st.text(max_size=25))
def test_legacy_and_structured_cache_keys_are_distinct(prompt):
    def key(model):
        return make_cache_key(
            messages=[{"role": "user", "content": prompt}], model="local", response_model=model, mode="json"
        )

    assert key(None) == key(None) != key(User)


@given(st.integers(-100, 0))
def test_lru_requires_a_positive_capacity(size):
    with pytest.raises(ValueError, match="maxsize must be > 0"):
        AutoCache(maxsize=size)


@given(st.integers(1, 4), st.lists(st.tuples(st.sampled_from("abcde"), st.none() | st.integers()), max_size=30))
def test_lru_reads_and_writes_update_recency(limit, steps):
    cache = AutoCache(maxsize=limit)
    history: dict[str, int] = {}
    for key, value in steps:
        old = history.pop(key, None)
        if value is None:
            assert cache.get(key) == old
            if old is not None:
                history[key] = old
        else:
            history[key] = value
            cache.set(key, value)
        if len(history) > limit:
            del history[next(iter(history))]
    assert {k: cache.get(k) for k in "abcde"} == {k: history.get(k) for k in "abcde"}


def test_disk_round_trip_and_ttl(tmp_path):
    with closing(DiskCache(str(tmp_path))) as cache:
        assert cache.get("missing") is None
        for ttl in (None, 60):
            cache.set("name", {"ttl": ttl}, ttl=ttl)
            assert cache.get("name") == {"ttl": ttl}


@given(name=st.text(max_size=30), ttl=st.integers(1, 1000), failures=st.integers(0, 2))
@settings(max_examples=12)
async def test_retries_preserve_the_initial_lookup_key(name, ttl, failures, asynchronous):
    user = User(name=name)
    calls = []

    def send(**kwargs):
        calls.append(kwargs)
        return chat_completion(content="{}" if len(calls) <= failures else user.model_dump_json())

    async def asend(**kwargs):
        return send(**kwargs)

    complete = asend if asynchronous else send
    cache = AutoCache()
    client = instructor.from_litellm(complete, mode=instructor.Mode.JSON, async_client=asynchronous)
    with patch.object(cache, "set", wraps=cache.set) as save:
        for _ in range(2):
            result = client.create(
                User, [dict(role="user", content="hello")], model="local", cache=cache, cache_ttl=ttl, max_retries=3
            )
            answer = await resolve(result, asynchronous)
            assert isinstance(answer, User) and answer.name == name
        assert len(calls) == failures + 1
        save.assert_called_once()
        assert save.call_args.kwargs["ttl"] == ttl


@given(st.text(max_size=32))
def test_model_only_and_native_completions_round_trip(name):
    cache = AutoCache()
    user = User(name=name)
    cache.set("old", user.model_dump_json())
    store_cached_response(cache, "new", user, ttl=15)
    assert json.loads(cache.get("new") or "")["raw"] is None
    for key in ("old", "new"):
        result = load_cached_response(cache, key, User)
        assert result == user and not hasattr(result, "_raw_response")

    raw = chat_completion(content=name)
    object.__setattr__(user, "_raw_response", raw)
    store_cached_response(cache, "full", user)
    result = load_cached_response(cache, "full", User)
    assert isinstance(result, User) and result.name == name
    restored = vars(result)["_raw_response"]
    assert restored.id == raw.id and restored.choices[0].message.content == name


def test_recursive_raw_response_uses_string_fallback(caplog):
    cache = AutoCache()
    cycle: list[Any] = []
    cycle.append(cycle)
    model = User(name="fallback")
    object.__setattr__(model, "_raw_response", cycle)
    store_cached_response(cache, "key", model)
    result = load_cached_response(cache, "key", User)
    assert isinstance(result, User) and result.name == model.name
    assert vars(result)["_raw_response"] == json.loads(cache.get("key") or "")["raw"] == "[[...]]"
    assert "Raw response could not be serialized as JSON" in caplog.text


@given(st.integers(), st.text(), st.binary(max_size=32))
def test_disk_codec_never_trusts_external_filenames_or_pickle_modes(mode, filename, data):
    """3ebf16fc. A database row cannot authorize a file operation or an executable decoder."""
    from diskcache.core import MODE_PICKLE

    codec = InlineDisk(".")
    with pytest.raises(UnsafeCacheEntry):
        codec.fetch(mode, filename, data, False)
    with pytest.raises(UnsafeCacheEntry):
        codec.fetch(MODE_PICKLE, None, data, False)


def test_disk_cache_rejects_unsafe_legacy_records_and_preserves_external_files(tmp_path, monkeypatch):
    import sqlite3

    import diskcache
    from diskcache.core import MODE_TEXT

    directory = tmp_path / "responses"
    outside = tmp_path / "outside.txt"
    outside.write_text("sentinel")
    with diskcache.Cache(str(directory)) as legacy:
        legacy.set("old-object", {"name": "pickled"})
        legacy.set("old-text", "inline text")
        legacy.set("file", "placeholder")
    with closing(sqlite3.connect(directory / "cache.db")) as db, db:
        db.execute("UPDATE Cache SET mode=?,filename=?,value=NULL WHERE key=?", (MODE_TEXT, "../outside.txt", "file"))

    def unexpected_unpickle(*_args, **_kwargs):
        raise AssertionError("cache reads must not invoke pickle")

    monkeypatch.setattr(diskcache.core.pickle, "load", unexpected_unpickle)
    with closing(DiskCache(directory=str(directory))) as cache:
        assert cache.get("old-object") is None
        assert cache.get("old-text") == "inline text"
        assert cache.get("file") is None
        cache.set("file", b"replacement")
        assert cache.get("file") == b"replacement"
        assert outside.read_text() == "sentinel"


def test_disk_cache_keeps_json_types_and_rejects_lossy_or_malformed_values(tmp_path):
    import io
    import sqlite3

    with closing(DiskCache(directory=str(tmp_path))) as cache:
        cache.set("json", {"items": [1, True, None]})
        assert cache.get("json") == {"items": [1, True, None]}
        with pytest.raises(TypeError):
            cache.set("tuple", (1, 2))
        with pytest.raises(TypeError):
            cache._cache.set(1, "invalid key")
        cache._cache.set("stream", io.BytesIO(b"safe"), read=True)
        assert cache.get("stream") == b"safe"
        assert "json" in list(cache._cache.iterkeys())
        with closing(sqlite3.connect(tmp_path / "cache.db")) as db, db:
            db.execute("UPDATE Cache SET value=? WHERE key=?", ("invalid", "json"))
            db.execute("UPDATE Cache SET raw=0 WHERE key=?", ("stream",))
        assert cache.get("json") is None
        with pytest.raises(ValueError, match="encoded cache key"):
            list(cache._cache.iterkeys())


def test_disk_cache_refuses_codec_overrides_and_database_symlinks(tmp_path):
    import diskcache

    with pytest.raises(TypeError, match="inline data codec"):
        DiskCache(str(tmp_path), disk=diskcache.Disk)
    (tmp_path / "cache.db").symlink_to(tmp_path / "outside.db")
    with pytest.raises(ValueError, match="local regular files"):
        DiskCache(str(tmp_path))


def test_disk_cache_refuses_a_directory_as_a_database_journal(tmp_path):
    (tmp_path / "cache.db-journal").mkdir()
    with pytest.raises(ValueError, match="local regular files"):
        DiskCache(str(tmp_path))
