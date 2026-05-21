from __future__ import annotations

from typing import Callable, Optional

import torch
from pydantic import BaseModel, ConfigDict

from torchadv.core import registry
from torchadv.core.interfaces import (
    AttackMetadata,
    Config,
    InferenceAttackPlugin,
    PluginStatus,
    TrainingDefenseMetadata,
)


class AdversarialTrainingDefenseConfig(BaseModel):
    """
    Configuration for batch-level adversarial training augmentation.

    This object intentionally does not include epochs, optimizers, loggers, or
    dataloaders. The caller owns the training loop. By default, the returned
    batch contains clean and adversarial inputs, matching the CleverHans
    adversarial-training objective that averages clean and adversarial losses.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    attack_name: str
    attack_factory: Optional[Callable[[AttackMetadata], InferenceAttackPlugin]] = None
    mix_clean_adv: bool = True


@registry.register_defense
class AdversarialTrainingDefense:
    """
    Training defense that returns adversarially augmented training batches.
    """

    metadata = TrainingDefenseMetadata(
        name="adversarial_training",
        stage=PluginStatus.INCUBATING,
        reference="""
            Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy.
            Explaining and Harnessing Adversarial Examples.
            In Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015), San Diego, USA, May 2015.
            https://arxiv.org/abs/1412.6572
        """,
        implementation_reference="""
            CleverHans adversarial training in utils_tf.model_train.
            When adversarial predictions are provided, CleverHans trains on the
            average of clean and adversarial model losses.
            https://cleverhans.io/cleverhans/_modules/cleverhans/utils_tf.html#model_train
        """,
    )

    def __init__(self, config: AdversarialTrainingDefenseConfig) -> None:
        self.config = config
        self._attack_cls = registry.load_attack(config.attack_name)
        self._metadata = self._attack_cls.metadata

    def _build_attack(self) -> InferenceAttackPlugin:
        if self.config.attack_factory is None:
            return self._attack_cls()
        return self.config.attack_factory(self._metadata)

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        config: Config,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return a batch suitable for an adversarial training step.

        The caller remains responsible for optimizer steps, loss computation,
        epoch control, metrics, and logging. With a mean-reduced loss,
        ``mix_clean_adv=True`` is equivalent to averaging the clean and
        adversarial losses for same-sized clean/adversarial batches.
        """

        clean_inputs = inputs.to(device=config.device, dtype=config.dtype)
        targets = targets.to(device=config.device)

        attack = self._build_attack()
        adv_inputs = attack.run(model, clean_inputs, targets, config)
        adv_inputs = adv_inputs.to(device=config.device, dtype=config.dtype)

        if not self.config.mix_clean_adv:
            return adv_inputs.detach(), targets

        batch_inputs = torch.cat([clean_inputs, adv_inputs], dim=0)
        batch_targets = torch.cat([targets, targets], dim=0)
        return batch_inputs.detach(), batch_targets
