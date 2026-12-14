## What changed?

Describe the behavior before and after the change. Link the issue or a
related PR if available.

## How can a reviewer reproduce it?

Provide the smallest synthetic input and the command for its offline test.
Include the provider, mode and SDK version when relevant. Omit credentials
and private payloads.

## Checks

- [ ] The regression case fails before the fix and passes afterward.
- [ ] I checked other callers of the changed code and reported any skipped checks.
- [ ] I updated the documentation and changelog for user-visible changes.

For provider declarations, run `uv run --no-sync python -m scripts.provider_reference --write`.
