from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_cerebras

__all__ = ["from_cerebras"]
__getattr__ = _exports(globals())
