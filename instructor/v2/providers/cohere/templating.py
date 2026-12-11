"""Cohere-specific message templating helpers."""

from instructor.v2.core.templating import _TextField

process_message = _TextField("message").process_message
