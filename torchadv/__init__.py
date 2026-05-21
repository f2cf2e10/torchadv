"""
torchadv
============

PyTorch-first adversarial robustness toolkit with plugin lifecycle support.
"""

from torchadv.core.discovery import discover_plugins
from torchadv.core import (
    AttackMetadata,
    Config,
    DefenseMetadata,
    InferenceAttackPlugin,
    InferenceDefensePlugin,
    PipelinePhase,
    PluginKind,
    PluginStatus,
    TrainingAttackPlugin,
    TrainingDefensePlugin,
    list_attacks,
    list_defenses,
    load_attack,
    load_defense,
    register_attack,
    register_defense,
    registry,
)
__all__ = [
    "discover_plugins",
    "AttackMetadata",
    "InferenceAttackPlugin",
    "TrainingAttackPlugin",
    "InferenceDefensePlugin",
    "TrainingDefensePlugin",
    "Config",
    "DefenseMetadata",
    "PluginKind",
    "PluginStatus",
    "PipelinePhase",
    "register_attack",
    "register_defense",
    "list_attacks",
    "list_defenses",
    "load_attack",
    "load_defense",
    "registry",
]
