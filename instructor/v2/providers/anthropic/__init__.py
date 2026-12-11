from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_anthropic

__all__ = ["from_anthropic"]
__getattr__ = _exports(globals())
