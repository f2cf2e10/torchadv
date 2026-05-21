"""
Incubating plugins grouped by type (attacks/defenses).
Importing this package ensures incubating plugins self-register.
"""

from . import attacks  # noqa: F401
from . import defenses  # noqa: F401

__all__ = ["attacks", "defenses"]
