"""Registry configuration and context validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from instructor._deprecations import warn_deprecated
from instructor._types import Context
from instructor.v2.core.errors import ConfigurationError

if TYPE_CHECKING:
    from instructor.v2.core.providers import Mode, Provider


class RegistryError(ConfigurationError):
    """Exception raised for registry-related configuration errors."""


class ValidationContextError(ConfigurationError):
    """Exception raised for validation context configuration errors."""


class RegistryValidationMixin:
    """Mixin providing registry validation helper methods."""

    @staticmethod
    def validate_mode_registration(provider: Provider, mode: Mode) -> None:
        """Validate that a mode is registered for a provider."""
        from instructor.v2.core.registry import mode_registry

        if not mode_registry.is_registered(provider, mode):
            available = mode_registry.list_modes()
            raise RegistryError(f"Mode {mode} is not registered for provider {provider}. Available modes: {available}")

    @staticmethod
    def validate_context_parameters(context: Context, validation_context: Context) -> Context:
        """Accept the legacy context keyword unless both names have a value."""
        if validation_context is None:
            return context
        if context is not None:
            raise ValidationContextError(
                "Cannot provide both 'context' and 'validation_context'. Use 'context' instead."
            )
        warn_deprecated("'validation_context' is deprecated. Use 'context' instead.")
        return validation_context
