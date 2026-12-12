---
authors:
  - jxnl
categories:
  - LLM
  - Pydantic
comments: true
date: 2024-10-23
description: Score a group of passages, validate the returned IDs and sort them locally.
draft: false
tags:
  - LLM
  - Pydantic
  - Instructor
  - Search Relevance
  - Reranking
---

# Building an LLM-based Reranker for your RAG pipeline

A retrieval system can return several passages that might answer a
question. Score them together and sort locally. Returning IDs keeps
the source text out of the model's output.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Setting up the environment

Install `instructor[openai,templates]` and set `OPENAI_API_KEY`.
Use passages you have permission to send together.

## Defining the reranking models

Every passage needs a stable, unique ID. The response includes a
score from 0 to 10 and brief supporting evidence for each ID. The
validator checks that all input IDs appear exactly once. It sorts
by score and preserves input order for ties.

## Creating the reranker function

```python
--8<-- "examples/reranker/run.py"
```

## Testing the reranker

Try a missing ID, a duplicate ID and two tied scores. The first
two cases should fail validation. A tie should keep the original
order. Then compare the ranking to judgments from people who know
the topic. Valid IDs and scores alone cannot guarantee relevance.

For large collections, retrieve a small candidate set before
reranking. Repeated passages and long explanations increase token
usage. See [pairwise judging](pairwise-llm-judge.md) for a single
question and passage.
