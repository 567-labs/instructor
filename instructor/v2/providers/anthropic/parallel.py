"""Compatibility imports for Anthropic parallel tool dispatch."""

from instructor.v2.dsl.parallel import AnthropicParallelBase, AnthropicParallelModel, ParallelBase, T
from instructor.v2.dsl.parallel import handle_anthropic_parallel_model as handle_parallel_model

__all__ = ["T", "ParallelBase", "AnthropicParallelBase", "AnthropicParallelModel", "handle_parallel_model"]
