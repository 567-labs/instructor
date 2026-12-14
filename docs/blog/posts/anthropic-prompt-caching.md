---
authors:
- ivanleomk
categories:
- Anthropic
comments: true
date: 2024-09-14
description: Find out when Claude reuses a prompt and how to read the usage counters.
draft: false
tags:
- prompt caching
- Anthropic
- API optimization
- cost reduction
- latency improvement
---

# Why should I use prompt caching?

When several questions depend on one long passage, Claude can reuse a
matching prefix of the prompt. Each question still reaches Anthropic
and generates a new answer. Caching can reduce repeated input
processing if the prefix is long enough and the cache entry is still
available.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## What the usage counters tell you

In the original example we asked Claude Haiku about an excerpt from
[Jane Austen's *Pride and Prejudice*](https://www.gutenberg.org/ebooks/1342).
These were the counts from two calls.

| Request | Cache creation input tokens | Cache read input tokens | Output tokens |
| --- | ---: | ---: | ---: |
| First | 2,856 | 0 | 119 |
| Second | 0 | 2,856 | 93 |

The two answers differed, even though the second call reused the
passage. These historical figures illustrate the counters. Pricing
and minimum prompt lengths depend on the model.

## Try it with Instructor

Use the regular Anthropic client. Place `cache_control` on the last
stable block and put the changing question after it. Use
`create_with_completion` to see the usage alongside the validated
answer. A positive `cache_read_input_tokens` count shows prompt reuse.

See the [current example](../../concepts/prompt_caching.md) for the full
request and the [Anthropic guide](../../integrations/anthropic.md) for
model setup. If you need the exact same answer again and want to avoid
a provider request, consider [response caching](../../concepts/caching.md).
