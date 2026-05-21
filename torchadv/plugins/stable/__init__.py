"""
Stable plugins grouped by type (attacks/defenses).

Currently acts as a placeholder until stable plugins are promoted.
"""

from . import attacks  # noqa: F401
from . import defenses  # noqa: F401

__all__ = ["attacks", "defenses"]
