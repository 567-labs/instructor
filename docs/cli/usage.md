---
title: Inspect OpenAI usage and costs
description: Read daily token counts and billed amounts for your organization or a project.
---

# Using the OpenAI API Usage CLI

Install `instructor[cli]` and supply `OPENAI_ADMIN_KEY` through your secret
manager. Project API keys cannot query OpenAI's organization reporting APIs.
The CLI never retries a request with another key.

## Monitoring API Usage

### View Usage Options

```bash
instructor usage list --help
```

### List Usage for Specific Number of Days

With only the admin key set, this shows daily
[completions usage](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/completions/)
for the organization. The seven UTC days include today. The default is today only.

```bash
instructor usage list --n 7
```

### Limit reporting to a project

When `OPENAI_API_KEY` is set, `--project-id` is required. Unset `OPENAI_API_KEY`
for organization-wide reporting. Instructor authenticates with the admin key.

```bash
instructor usage list --n 7 --project-id proj_example
```

### Inspect billed amounts

```bash
instructor usage list --costs --n 7 --project-id proj_example
```

The [Costs API](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/costs)
reports amounts and currencies by line item. Some billing items may be unassigned
to a project. Reports can lag recent requests, so an empty result does not
establish zero use.

Instructor 2.0 removes the old project-key endpoint and its static price table.
If you lack admin access, use the [usage dashboard](https://platform.openai.com/usage)
with your existing permissions.
