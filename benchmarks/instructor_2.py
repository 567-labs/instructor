"""Compare two source trees offline in alternating, isolated Python processes."""

import sys
from time import perf_counter_ns

COLD = (
    "import",
    "from_provider",
    "from_openai",
    "from_anthropic",
    "openai_client",
    "anthropic_client",
)


def cold(name):
    start = perf_counter_ns()
    import instructor

    client = None
    if name.endswith("_client"):
        sdk = name.removesuffix("_client")
        client = instructor.from_provider(
            f"{sdk}/local", api_key="local", base_url="https://example.invalid"
        )
    elif name != "import":
        assert callable(getattr(instructor, name))
    elapsed = perf_counter_ns() - start
    if client is not None:
        assert client.client is not None
        client.client.close()
    return {name: elapsed / 1_000}


def dictionary_timings(n):
    from timeit import timeit

    from instructor.core.retry import extract_messages
    from instructor.utils import (
        combine_system_messages,
        extract_system_messages,
        update_genai_kwargs,
    )

    system = "You are a helpful assistant."
    blocks = [{"type": "text", "text": system}]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "hi"},
    ]
    config = dict(max_tokens=2000, temperature=0.5, n=1, top_p=0.9, stop=["###"])
    timings = {}

    def record(label, fn, *args):
        fn(*args)
        timings[label] = timeit(lambda: fn(*args), number=n) * 1e6 / n

    for key in ("messages", "contents", "chat_history"):
        record(f"select_{key}", extract_messages, {key: messages})
    record("select_empty", extract_messages, {})
    for i, existing in enumerate((system, blocks, None)):
        for j, new in enumerate((system, blocks)):
            record(f"combine_{i}_{j}", combine_system_messages, existing, new)
        record(f"extract_system_{i}", extract_system_messages, messages[i:])
    request = {"messages": messages, "generation_config": config}
    record("genai_options", update_genai_kwargs, request, {})
    return timings


def warm(iterations):
    import gc
    import io
    import json
    from collections.abc import Iterable
    from contextlib import redirect_stdout
    from importlib import import_module

    from anthropic.types import Message
    from openai import DefaultHttpxClient, OpenAI
    from openai.types.chat import ChatCompletion
    from pydantic import BaseModel, create_model

    import instructor
    from instructor.v2.core.multimodal import autodetect_media
    from instructor.v2.core.patch import patch_v2
    from instructor.v2.core.response_model import prepare_response_model
    from instructor.v2.core.templating import handle_templating

    class Item(BaseModel):
        number: int

    class Answer(BaseModel):
        items: list[Item]

    messages = [{"role": "user", "content": "Extract the number 42"}]
    payload = {"items": [{"number": 42}]}
    call = {
        "id": "a",
        "type": "function",
        "function": {"name": "Answer", "arguments": json.dumps(payload)},
    }
    reply = {"role": "assistant", "tool_calls": [call]}
    usage = {"completion_tokens": 3, "prompt_tokens": 2, "total_tokens": 5}
    chat: dict[str, object] = dict(
        id="local",
        model="local",
        object="chat.completion",
        created=1,
        choices=[{"index": 0, "finish_reason": "tool_calls", "message": reply}],
    )
    block = dict(id="a", name="Answer", type="tool_use", input=payload)
    anthropic = dict(
        id="local",
        model="local",
        role="assistant",
        type="message",
        stop_reason="tool_use",
        content=[block],
        usage={"input_tokens": 2, "output_tokens": 3},
    )
    timings = {}

    def measure(label, call, n=iterations):
        gc.collect()  # Release cycles from the previous workload. GC stays on during timing.
        call()  # Prime caches outside the timer.
        start = perf_counter_ns()
        for _ in range(n):
            result = call()
        timings[label] = (perf_counter_ns() - start) / (1000 * n)
        return result

    def extract(client):
        result = client.create(Answer, messages, model="local")
        assert result.items[0].number == 42

    def replay(label, provider, model, data):
        # Both versions annotate usage. Never recycle a measured SDK object.
        records = iter([model.model_validate(data) for _ in range(iterations + 1)])
        create = patch_v2(lambda **_kw: next(records), provider, instructor.Mode.TOOLS)
        client = instructor.Instructor(None, create, provider=provider)
        measure(label, lambda: extract(client))

    replay("chat_no_usage", instructor.Provider.OPENAI, ChatCompletion, chat)
    chat["usage"] = usage
    replay("chat", instructor.Provider.OPENAI, ChatCompletion, chat)
    replay("messages", instructor.Provider.ANTHROPIC, Message, anthropic)

    # SDK 2 and 3 use different HTTPX modules. Use the installed SDK's transport.
    transport = import_module(DefaultHttpxClient.__base__.__module__.split(".")[0])
    body = json.dumps(chat).encode()

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        return transport.Response(
            200, content=body, headers={"content-type": "application/json"}
        )

    http = DefaultHttpxClient(
        transport=transport.MockTransport(respond), trust_env=False
    )
    with OpenAI(
        api_key="local",
        base_url="https://example.invalid/v1",
        http_client=http,
        max_retries=0,
    ) as sdk:
        client = instructor.from_openai(sdk)
        measure("chat_mock_http", lambda: extract(client))

    text = "What does this show?"
    assert measure("detect_text", lambda: autodetect_media(text)) == text
    image = "data:image/png;base64,iVBORw0KGgo="
    assert measure("detect_image", lambda: autodetect_media(image)).source == image

    context = {"value": 42}
    history = {"messages": messages * 12}
    assert (
        measure(
            "literal_history",
            lambda: handle_templating(history, instructor.Mode.TOOLS, context=context),
        )
        == history
    )

    measure("prepare_nullable_record", lambda: prepare_response_model(Item | None))
    measure("prepare_integer", lambda: prepare_response_model(int))
    measure("prepare_iterable", lambda: prepare_response_model(Iterable[Item]))

    class Record(BaseModel):
        text: str
        count: int

    group = Record
    for depth in range(7):
        left = create_model(f"Left{depth}", item=(group, ...))
        right = create_model(f"Right{depth}", item=(group, ...))
        group = create_model(f"Branch{depth}", left=(left, ...), right=(right, ...))
    start = perf_counter_ns()
    compiled = instructor.Partial[group]
    timings["compile_shared_partial"] = (perf_counter_ns() - start) / 1000
    measure("reuse_shared_partial", lambda: instructor.Partial[group], 2)
    assert issubclass(compiled, group)

    partial = instructor.Partial[Record]
    from instructor.v2.dsl.partial import PartialBase

    assert issubclass(partial, PartialBase)
    for label, text in (
        ("partial_stream", "x" * 135),
        ("escaped_partial_stream", 'x"\n\\é ' * 24),
    ):
        chunks = list(json.dumps({"text": text, "count": 42}))
        items = measure(
            label,
            lambda chunks=chunks: list(partial.model_from_chunks(chunks)),
            max(1, iterations // 10),
        )
        assert items[-1].count == 42 and items[-1].text == text

    schema = instructor.IterableModel(Item)
    blob = json.dumps({"tasks": [{"number": i} for i in range(60)]})
    for label, width in (
        ("iterable_stream_60", len(blob)),
        ("iterable_8_chars", 8),
        ("iterable_1_char", 1),
    ):
        chunks = [blob[i : i + width] for i in range(0, len(blob), width)]
        for lazy in (False, True):
            items = measure(
                f"{label}_lazy" if lazy else label,
                lambda chunks=chunks, lazy=lazy: list(
                    schema.tasks_from_chunks(iter(chunks) if lazy else chunks)
                ),
                max(1, iterations // 10),
            )
            assert [row.number for row in items] == list(range(60))
    batch = instructor.BatchProcessor("openai/local", Answer)
    rows = [messages] * 200
    with redirect_stdout(io.StringIO()):
        result = measure("batch_200", lambda: batch.create_batch_from_messages(rows), 2)
    assert len(result.getvalue().splitlines()) == 200
    return timings | dictionary_timings(10 * iterations)


def worker(tree, workload, iterations):
    sys.path.insert(0, tree)
    result = warm(int(iterations)) if workload == "warm" else cold(workload)
    import json
    from pathlib import Path

    path = sys.modules["instructor"].__file__
    assert path and Path(path).resolve().parent == Path(tree) / "instructor"
    print(json.dumps(result))


def main():
    import argparse
    import json
    import subprocess
    from importlib.metadata import version
    from pathlib import Path
    from statistics import median

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "--candidate", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.iterations) < 1:
        parser.error("Samples and iterations must be positive")
    trees = [args.baseline.resolve(), args.candidate.resolve()]
    for tree in trees:
        if not (tree / "instructor" / "__init__.py").is_file():
            parser.error(f"No Instructor checkout at {tree}")

    samples = {}
    for i in range(args.samples):
        for workload in (*COLD, "warm"):
            for side in (0, 1) if i % 2 == 0 else (1, 0):
                raw = subprocess.check_output(
                    [
                        sys.executable,
                        "-I",
                        __file__,
                        "--worker",
                        str(trees[side]),
                        workload,
                        str(args.iterations),
                    ]
                )
                for metric, value in json.loads(raw).items():
                    samples.setdefault(metric, ([], []))[side].append(value)
    print(f"{'Median µs/op':<24}{'baseline':>12}{'candidate':>12}{'ratio':>10}")
    for name, (before, after) in samples.items():
        old, new = median(before), median(after)
        print(f"{name:<24}{old:>12.2f}{new:>12.2f}{old / new:>9.2f}x")
    if args.output:
        packages = (
            "openai",
            "anthropic",
            "pydantic",
            "pydantic-core",
            "jiter",
            "tenacity",
        )
        report = dict(
            python=sys.version,
            dependencies={key: version(key) for key in packages},
            iterations=args.iterations,
            samples_us=samples,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
