---
title: Claude web search
slug: using-anthropics-web-search-with-instructor-for-real-time-data
description: Use Anthropic web search with Instructor to retrieve recent UFC results and extract them into a structured Python response.
date: 2025-05-07
authors:
  - jxnl
categories:
  - tutorials
  - anthropic
  - structured-data
---

# Using Anthropic's Web Search with Instructor for Real-Time Data

Anthropic's new web search tool, when combined with Instructor, provides a powerful way to get real-time, structured data from the web. This allows you to build applications that can answer questions and provide information that is up-to-date, going beyond the knowledge cut-off of large language models.

In this post, we'll explore how to use the `web_search` tool with Instructor to fetch the latest information and structure it into a Pydantic model. Even a simple structure can be very effective for clarity and further processing.

<!-- more -->

## How it Works

The web search tool enables Claude models to perform web searches during a generation. When you provide the `web_search` tool in your API request, Claude can decide to use it if the prompt requires information it doesn't have. The API then executes the search, provides the results back to Claude, and Claude can then use this information to generate a response. Importantly, Claude will cite its sources from the search results. You can find more details in the [official Anthropic documentation](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).

Instructor simplifies this process by allowing you to define a Pydantic model for the desired output structure. When Claude uses the web search tool and formulates an answer, Instructor ensures that the final output conforms to your defined schema.

## Ask a question with source links

Use the Anthropic extra and set `ANTHROPIC_API_KEY`. JSON mode leaves the
server-side web search tool available. This example uses the basic search
version and allows up to three searches per request. Search may incur charges.

```python
--8<-- "examples/anthropic-web-tool/run.py"
```

The URL type checks the format of a citation. Open the source and verify the
claim before relying on it. Use `create_with_completion` to keep the original
Claude message and its search results alongside the validated answer.

## Key Benefits

- **Real-Time Information**: Access the latest data directly from the web.
- **Structured Output**: Even with a simple model, Instructor ensures the output is a Pydantic object, making it easy to work with programmatically.
- **Source Citations**: Claude automatically cites sources, allowing for verification (details in the API response, not shown in this simplified example).
- **Reduced Hallucinations**: By relying on web search for factual, up-to-the-minute data, the likelihood of the LLM providing incorrect or outdated information is reduced.

## Configuring the Web Search Tool

Anthropic provides several options to configure the web search tool:

- `max_uses`: Limit the number of searches Claude can perform in a single request.
- `allowed_domains`: Restrict searches to a list of specific domains.
- `blocked_domains`: Prevent searches on certain domains.
- `user_location`: Localize search results by providing an approximate location (city, region, country, timezone).

For example, to limit searches to 3 and only allow results from `espn.com` and `ufc.com`:

```python
tools = [
    {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 3,
        "allowed_domains": ["espn.com", "ufc.com"],
    }
]
```

You cannot use `allowed_domains` and `blocked_domains` in the same request.

## Conclusion

Combining Anthropic's web search tool with Instructor's structured data capabilities opens up exciting possibilities for building dynamic, information-rich applications. Whether you're tracking sports scores, news updates, or market trends, this powerful duo can help you access and organize real-time web data effectively, even with simple Pydantic models.

Check out the example code in `examples/anthropic-web-tool/run.py` to see this implementation, and refer to the [Anthropic web search documentation](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool) for more in-depth information on the tool's capabilities.
