from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_mistral

__all__ = ["from_mistral"]
__getattr__ = _exports(globals())
