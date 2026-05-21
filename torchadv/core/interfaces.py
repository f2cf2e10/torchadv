from __future__ import annotations

from enum import Enum
from typing import Optional, Protocol, runtime_checkable
import torch
from pydantic import BaseModel, ConfigDict


class PluginStatus(str, Enum):
    INCUBATING = "incubating"
    STABLE = "stable"
    DEPRECATED = "deprecated"


class PluginKind(str, Enum):
    ATTACK = "attack"
    DEFENSE = "defense"


class PipelinePhase(str, Enum):
    INFERENCE = "inference"
    TRAINING = "training"


class PluginMetadata(BaseModel):
    """
    Metadata shared by every plugin.
    The default stage is ``INCUBATING`` so stable plugins should override it explicitly.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: PluginKind
    stage: PluginStatus = PluginStatus.INCUBATING
    reference: str
    implementation_reference: Optional[str] = None


class AttackMetadata(PluginMetadata):
    """
    Metadata helpers used by attack plugins.
    """

    kind: PluginKind = PluginKind.ATTACK
    phase: PipelinePhase


class TrainingAttackMetadata(AttackMetadata):
    """
    Metadata helper for training-time attacks.
    """

    phase: PipelinePhase = PipelinePhase.TRAINING


class InferenceAttackMetadata(AttackMetadata):
    """
    Metadata helper for inference-time attacks.
    """

    phase: PipelinePhase = PipelinePhase.INFERENCE


class DefenseMetadata(PluginMetadata):
    kind: PluginKind = PluginKind.DEFENSE


class TrainingDefenseMetadata(DefenseMetadata):
    """
    Metadata helper for defenses applied while training.
    """

    phase: PipelinePhase = PipelinePhase.TRAINING


class InferenceDefenseMetadata(DefenseMetadata):
    """
    Metadata helper for defenses applied during inference/evaluation.
    """

    phase: PipelinePhase = PipelinePhase.INFERENCE


class Config(BaseModel):
    """
    Runtime configuration shared with plugins.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    device: torch.device
    dtype: torch.dtype


@runtime_checkable
class Plugin(Protocol):
    """Base protocol shared by every plugin type."""

    metadata: PluginMetadata


@runtime_checkable
class InferenceAttackPlugin(Plugin, Protocol):
    """
    Protocol describing the entry point for inference-time adversarial attacks.
    """

    metadata: InferenceAttackMetadata

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        config: Config,
    ) -> torch.Tensor:
        ...


@runtime_checkable
class TrainingAttackPlugin(Plugin, Protocol):
    """Protocol describing adversarial attacks intended for training batches."""

    metadata: TrainingAttackMetadata

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        config: Config,
    ) -> torch.Tensor:
        ...


@runtime_checkable
class TrainingDefensePlugin(Plugin, Protocol):
    """Protocol describing defenses applied to training batches."""

    metadata: TrainingDefenseMetadata

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        config: Config,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...


@runtime_checkable
class InferenceDefensePlugin(Plugin, Protocol):
    """Protocol describing defenses applied at inference/evaluation time."""

    metadata: InferenceDefenseMetadata

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        config: Config,
    ) -> torch.Tensor:
        ...
