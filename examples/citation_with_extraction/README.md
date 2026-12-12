# Extract source quotes locally

The [Python example](citation_fuzzy_match.py) uses Instructor's
`CitationMixin`. The [FastAPI example](main.py) also returns character
positions and bounds the cost of fuzzy matching. Both omit uncited facts.
A quote's presence alone cannot establish that the claim is true.

## Run the app

From the repository root, set `OPENAI_API_KEY` and start the local server.

```sh
uv run --extra openai --extra citations --with fastapi --with uvicorn \
  uvicorn --app-dir examples/citation_with_extraction main:app --host 127.0.0.1
```

Requests send the supplied text to OpenAI and may incur charges.
Only run this example on a trusted machine. The endpoint has no access
controls and uses the server's API key when available.

```sh
curl -N http://127.0.0.1:8000/extract \
  -H 'Content-Type: application/json' \
  -d '{"context": "Mina studied at Waterloo.", "query": "Where did Mina study?"}'
```

Each server-sent event includes a claim, half-open character offsets and
the corresponding source substrings. The stream ends with `[DONE]`.

```text
data: {"body": "Mina studied at Waterloo.", "spans": [[16, 24]], "citation": ["Waterloo"]}

data: [DONE]
```

For the exact input above, `context[16:24]` is `"Waterloo"`.
