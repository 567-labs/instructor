"""Legacy provider imports. Client modules re-export the V2 factory, and utils resolve its helpers on demand."""

from __future__ import annotations

from instructor import _public
from instructor.v2.core.provider_specs import PUBLIC_FACTORY_ATTRS

__all__, __getattr__ = _public(globals(), *PUBLIC_FACTORY_ATTRS.values())
