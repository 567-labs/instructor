# Trace an async FastAPI app with Logfire

Start the local server from the repository root with `OPENAI_API_KEY` set.

```sh
uv run --extra openai --with-requirements examples/logfire-fastapi/requirements.txt \
  uvicorn --app-dir examples/logfire-fastapi server:app --host 127.0.0.1
```

The example keeps one OpenAI client open for the lifetime of the app,
limits concurrent requests to four, and closes streams on disconnect.
`/user` extracts one record, `/many-users` accepts a list of queries, and
`/extract` streams server-sent events.

```sh
curl -N http://127.0.0.1:8000/extract \
  -H 'Content-Type: application/json' \
  -d '{"query": "Mina is 32 and Omar is 40."}'
```

Only run the app on a trusted machine. Requests use the server's OpenAI
key and may incur charges. Traces can contain request and response data.
The example disables sending traces to Logfire.
