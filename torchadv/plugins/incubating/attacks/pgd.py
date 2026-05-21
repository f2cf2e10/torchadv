from __future__ import annotations

import torch
from typing import Optional, Tuple

from torchadv.core import registry
from torchadv.core.interfaces import Config, InferenceAttackMetadata, PluginStatus
from torchadv.utils.device import temporary_model_state


@registry.register_attack
class PGD:
    metadata = InferenceAttackMetadata(
        name="PGD",
        stage=PluginStatus.INCUBATING,
        reference="""
            Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt,
            Dimitris Tsipras, and Adrian Vladu.
            Towards Deep Learning Models Resistant to Adversarial Attacks.
            ICLR 2018.
            https://arxiv.org/abs/1706.06083
            """,
        implementation_reference="""
            MadryLab MNIST Challenge LinfPGDAttack.
            https://github.com/MadryLab/mnist_challenge/blob/master/pgd_attack.py
            """,
    )

    def __init__(
        self,
        loss_fn: Optional[torch.nn.Module] = None,
        epsilon: float = 0.3,
        domain: Tuple[float, float] = (0.0, 1.0),
        alpha: Optional[float] = None,
        a: Optional[float] = None,
        steps: int = 40,
        k: Optional[int] = None,
        random_start: bool = False,
        targeted: bool = False,
    ) -> None:
        self.loss_fn = loss_fn or torch.nn.CrossEntropyLoss()
        self.epsilon = epsilon
        self.domain = domain
        self.alpha = self._resolve_step_size(alpha=alpha, a=a, epsilon=epsilon)
        self.steps = k if k is not None else steps
        self.random_start = random_start
        self.targeted = targeted

    def _resolve_step_size(
        self,
        alpha: Optional[float],
        a: Optional[float],
        epsilon: float,
    ) -> float:
        if alpha is not None and a is not None and alpha != a:
            raise ValueError("PGD received both alpha and a with different values.")
        if alpha is not None:
            return alpha
        if a is not None:
            return a
        return epsilon / 4

    def _project(self, inputs_adv: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        inputs_adv = torch.max(
            torch.min(inputs_adv, inputs + self.epsilon),
            inputs - self.epsilon,
        )
        return torch.clamp(inputs_adv, min=self.domain[0], max=self.domain[1])

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        config: Config,
    ) -> torch.Tensor:
        if targets is None:
            raise ValueError("PGD requires target labels during attack execution.")

        with temporary_model_state(model, config.device, config.dtype) as state:
            inputs = inputs.to(device=config.device, dtype=config.dtype)
            targets = targets.to(device=config.device)

            inputs_adv = inputs.detach().clone()

            if self.random_start:
                inputs_adv = inputs_adv + torch.empty_like(inputs_adv).uniform_(
                    -self.epsilon, self.epsilon
                )
                inputs_adv = torch.clamp(inputs_adv, self.domain[0], self.domain[1])

            for _ in range(self.steps):
                inputs_adv = inputs_adv.detach().requires_grad_(True)
                logits = model(inputs_adv)
                model.zero_grad()
                loss = self.loss_fn(logits, targets)
                if loss.ndim > 0:
                    loss = loss.sum()
                if self.targeted:
                    loss = -loss
                loss.backward()
                grad = inputs_adv.grad
                if grad is None:
                    raise RuntimeError("PGD failed to obtain gradients for the input.")

                inputs_adv = inputs_adv + self.alpha * grad.sign()
                inputs_adv = self._project(inputs_adv, inputs)
        return inputs_adv.detach().to(device=state.device, dtype=state.dtype)
