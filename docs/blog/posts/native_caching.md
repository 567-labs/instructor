---
authors:
- jxnl
categories:
- Performance Optimization
- Cost Reduction
- API Efficiency
- Python Development
comments: true
date: 2025-01-08
description: Instructor 1.9.1 introduced response caching. Learn when to reuse an answer and how to measure the calls you save.
draft: false
slug: native-caching-v1-9-1
tags:
- Python
- Caching
- Performance Optimization
- API Cost Optimization
- LLM Applications
- Production Scaling
- from_provider
---

# Reuse validated responses with Instructor

Instructor 1.9.1 introduced a cache for structured responses. Say a worker
reprocesses the same document after a restart. If its request and validation
policy still match a stored entry, the worker can validate the earlier answer
locally and skip the provider call.

<!-- more -->

## Choose what to reuse

A [response cache](../../concepts/caching.md) works well for repeated
extractions where the same answer is useful. If the prompt shares a long
prefix but each question needs a fresh answer, consider
[provider prompt caching](../../concepts/prompt_caching.md) instead.

- Use `AutoCache` to keep recent answers in one process.
- Use `DiskCache` for persistent storage. Install the `diskcache` extra and
  use a private directory.
- Implement `BaseCache` to use a shared store such as Redis.

Current Instructor versions give each patched client a private cache
namespace. To reuse answers after a restart, set the same namespace for
requests from the same endpoint, account and tenant. Change it when validation
rules change. See the [setup examples and cache limits](../../concepts/caching.md).

## Measure the savings

A cache hit avoids a request. A miss still pays for extraction and any
[retries](../../concepts/retrying.md). Savings depend on how often requests
repeat before entries expire or are evicted.

Count requests at the SDK transport and measure elapsed time around the
whole operation. [Stored usage](../../concepts/usage.md) can describe the
original request even on a hit. For workloads with few repeated requests,
check whether the cost of storing and validating answers is worthwhile.
