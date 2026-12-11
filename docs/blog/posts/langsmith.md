---
authors:
- jxnl
categories:
- LLM Techniques
comments: true
date: 2024-02-18
description: Trace the OpenAI requests that Instructor actually sends through an async client.
draft: false
slug: seamless-support-with-langsmith
tags:
- LangSmith
- OpenAI
- LLM
- Python
- API Development
---

# Trace Instructor calls with LangSmith

[LangSmith](https://www.langchain.com/langsmith) can trace OpenAI calls
without a LangChain model. To keep tracing active, instrument the SDK
client first and hand that same object to Instructor.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## LangSmith

If the application owns an `AsyncOpenAI` client named `sdk`, call
`instructor.from_openai(wrap_openai(sdk), model="gpt-6-luna")`.
The resulting client is asynchronous. Creating another client with
`from_provider` would leave the instrumentation on the first instance.

The [runnable classification guide](../../examples/batch_classification_langsmith.md)
shows the imports, credentials and client lifetime. It uses a semaphore
to bound concurrent requests and returns validated labels in input order.
Each question makes a separate request. A [batch job](../../concepts/batch.md)
is a different option when you can wait for results.

Traces may contain your input and the model's response. Check your
LangSmith project and access settings before enabling tracing. The
screenshot below illustrates a trace from an earlier version of the example.

![LangSmith trace for a classification request](./img/langsmith.png)
