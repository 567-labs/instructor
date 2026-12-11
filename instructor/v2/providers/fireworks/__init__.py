from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_fireworks

__all__ = ["from_fireworks"]
__getattr__ = _exports(globals())
