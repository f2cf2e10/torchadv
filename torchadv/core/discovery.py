from __future__ import annotations

from importlib.metadata import entry_points
from typing import Callable, Iterable

from torchadv.core import registry
from torchadv.core.interfaces import PluginKind

ATTACK_GROUP = "torchadv.attacks"
DEFENSE_GROUP = "torchadv.defenses"


def _load(callable_or_class) -> type:
    """
    Normalize entry point targets to classes.

    Entry points may expose a class directly or a factory returning the class.
    """
    if isinstance(callable_or_class, type):
        return callable_or_class
    result = callable_or_class()
    if not isinstance(result, type):
        raise TypeError("Plugin entry point must return a class")
    return result


def _iter_entry_points(group: str) -> Iterable:
    """Return entry points for ``group`` supporting both new and legacy APIs."""
    eps = entry_points()
    if hasattr(eps, "select"):
        return eps.select(group=group)
    return eps.get(group, [])


def _discover(group: str, register: Callable[[type], type], expected_kind: PluginKind) -> None:
    """Load entry points for ``group`` and register them after kind validation."""
    for ep in _iter_entry_points(group):
        cls = _load(ep.load())
        metadata = getattr(cls, "metadata", None)
        if metadata is None or getattr(metadata, "kind", None) is not expected_kind:
            raise ValueError(
                f"Entry point '{ep.name}' in group '{group}' must declare kind='{expected_kind.value}'"
            )
        register(cls)


def discover_plugins() -> None:
    """Load and register plugins exposed via package entry points."""
    _discover(ATTACK_GROUP, registry.register_attack, PluginKind.ATTACK)
    _discover(DEFENSE_GROUP, registry.register_defense, PluginKind.DEFENSE)
