"""
Core namespace exposing interfaces, registry helpers, and built-in plugins.
"""

from torchadv.core.interfaces import (
    AttackMetadata,
    InferenceAttackPlugin,
    TrainingAttackPlugin,
    InferenceDefensePlugin,
    TrainingDefensePlugin,
    Config,
    DefenseMetadata,
    PluginKind,
    PluginStatus,
    PipelinePhase,
)
from torchadv.core.registry import (
    list_attacks,
    list_defenses,
    load_attack,
    load_defense,
    register_attack,
    register_defense,
)
from torchadv.core import registry  # noqa: F401  # ensure decorators accessible to plugin modules
## These are needed to populate the registry
from torchadv.plugins import incubating # noqa: F401
from torchadv.plugins import stable # noqa: F401

__all__ = [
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
    "list_attacks",
    "list_defenses",
    "load_attack",
    "load_defense",
    "register_attack",
    "register_defense",
    "registry",
]
