from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_groq

__all__ = ["from_groq"]
__getattr__ = _exports(globals())
