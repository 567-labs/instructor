---
title: Manage OpenAI files
description: Upload, inspect and download OpenAI files from the Instructor CLI.
---

# Manage OpenAI files

Install `instructor[cli,openai]` and set `OPENAI_API_KEY` for the project
that owns the files. Each command talks to the OpenAI Files API.

## Upload and list files

```bash
instructor files upload notes.pdf
instructor files upload requests.jsonl --purpose batch
instructor files list
```

Uploads default to `user_data`. Other supported purposes are `batch`,
`vision`, `evals` and `assistants`. OpenAI may restrict file types and
purposes by project. For batch input and results, see the [batch guide](batch.md).

## Inspect or download a file

Use the file ID returned by the upload or list command.

```bash
instructor files status file-123
instructor files download file-123 notes.pdf
```

Upload waits for processing and exits with an error if processing fails.
When a file can be retrieved but OpenAI omits the deprecated status field,
Instructor considers the file available. Downloads preserve the original bytes
and replace the destination only after the transfer succeeds.

## Delete a file

`instructor files delete FILE_ID` deletes a remote file. Check the project
and file ID first. Neither listing nor downloading files deletes them.
