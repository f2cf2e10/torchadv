from __future__ import annotations

from typing import Dict, Iterable, List, Type, Union, overload

from torchadv.core.interfaces import (
    AttackMetadata,
    InferenceAttackMetadata,
    InferenceAttackPlugin,
    DefenseMetadata,
    InferenceDefenseMetadata,
    InferenceDefensePlugin,
    Plugin,
    PluginKind,
    PluginStatus,
    TrainingAttackMetadata,
    TrainingAttackPlugin,
    TrainingDefenseMetadata,
    TrainingDefensePlugin,
)


_plugins: Dict[str, Type[Plugin]] = {}


def register(cls: Type[Plugin]) -> Type[Plugin]:
    """Register a plugin class using ``metadata.name`` as the unique key."""
    key = cls.metadata.name
    if key in _plugins:
        raise ValueError(f"Plugin '{key}' already registered")
    _plugins[key] = cls
    return cls


@overload
def register_attack(cls: Type[InferenceAttackPlugin]
                    ) -> Type[InferenceAttackPlugin]: ...


@overload
def register_attack(cls: Type[TrainingAttackPlugin]
                    ) -> Type[TrainingAttackPlugin]: ...


def register_attack(cls: Type[Plugin]) -> Type[Plugin]:
    """
    Register a training or inference attack plugin.

    Performs structural validation against the relevant attack protocol
    before delegating to :func:`register`.
    """
    metadata = getattr(cls, "metadata", None)
    if isinstance(metadata, InferenceAttackMetadata):
        if not hasattr(cls, "run"):
            raise TypeError(
                "Inference attack plugins must define a 'run' method")
    elif isinstance(metadata, TrainingAttackMetadata):
        if not hasattr(cls, "run"):
            raise TypeError(
                "Training attack plugins must define a 'run' method")
    else:
        raise TypeError("Attack plugins must declare AttackMetadata")
    if metadata.kind is not PluginKind.ATTACK:
        raise ValueError("Attack metadata must set kind=PluginKind.ATTACK")
    return register(cls)


@overload
def register_defense(cls: Type[TrainingDefensePlugin]
                     ) -> Type[TrainingDefensePlugin]: ...


@overload
def register_defense(cls: Type[InferenceDefensePlugin]
                     ) -> Type[InferenceDefensePlugin]: ...


def register_defense(cls: Type[Plugin]) -> Type[Plugin]:
    """
    Register a training or inference defense plugin.

    Ensures the class exposes the expected entry point and metadata prior to
    delegating to :func:`register`.
    """
    metadata = getattr(cls, "metadata", None)
    if isinstance(metadata, TrainingDefenseMetadata):
        if not hasattr(cls, "run"):
            raise TypeError(
                "Training defense plugins must define a 'run' method")
    elif isinstance(metadata, InferenceDefenseMetadata):
        if not hasattr(cls, "run"):
            raise TypeError(
                "Inference defense plugins must define a 'run' method")
    else:
        raise TypeError("Defense plugins must declare DefenseMetadata")
    if metadata.kind is not PluginKind.DEFENSE:
        raise ValueError("Defense metadata must set kind=PluginKind.DEFENSE")
    return register(cls)


def list_plugins(
    kind: PluginKind | None = None,
    stage: PluginStatus | None = None,
) -> List[str]:
    """Return sorted plugin names optionally filtered by kind/stage."""
    names = []
    for name, cls in _plugins.items():
        metadata = cls.metadata
        if kind is not None and metadata.kind is not kind:
            continue
        if stage is not None and metadata.stage is not stage:
            continue
        names.append(name)
    return sorted(names)


def load(name: str) -> Type[Plugin]:
    """Load a plugin class by name raising ``KeyError`` when unknown."""
    try:
        return _plugins[name]
    except KeyError as exc:
        raise KeyError(f"Unknown plugin '{name}'") from exc


def iter_plugins(
    kind: PluginKind | None = None,
    stage: PluginStatus | None = None,
) -> Iterable[Type[Plugin]]:
    """Iterate over (filtered) registered plugin classes."""
    for cls in _plugins.values():
        metadata = cls.metadata
        if kind is not None and metadata.kind is not kind:
            continue
        if stage is not None and metadata.stage is not stage:
            continue
        yield cls


def list_attacks(stage: PluginStatus | None = None) -> List[str]:
    """Return the names of all registered attack plugins."""
    return list_plugins(kind=PluginKind.ATTACK, stage=stage)


def list_defenses(stage: PluginStatus | None = None) -> List[str]:
    """Return the names of all registered defense plugins."""
    return list_plugins(kind=PluginKind.DEFENSE, stage=stage)


def load_attack(name: str) -> Union[Type[InferenceAttackPlugin], Type[TrainingAttackPlugin]]:
    """Load an attack plugin, ensuring it is an attack."""
    cls = load(name)
    metadata = getattr(cls, "metadata", None)
    if not isinstance(metadata, AttackMetadata):
        raise TypeError(f"Plugin '{name}' is not an attack")
    return cls


def load_defense(name: str) -> Union[Type[TrainingDefensePlugin], Type[InferenceDefensePlugin]]:
    """Load a defense plugin, ensuring it is a defense."""
    cls = load(name)
    metadata = getattr(cls, "metadata", None)
    if not isinstance(metadata, DefenseMetadata):
        raise TypeError(f"Plugin '{name}' is not a defense")
    return cls
