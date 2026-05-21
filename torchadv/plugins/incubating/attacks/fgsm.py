from __future__ import annotations

import torch
from typing import Optional, Tuple

from torchadv.core import registry
from torchadv.core.interfaces import Config, InferenceAttackMetadata, PluginStatus
from torchadv.utils.device import temporary_model_state
from torchadv.utils.norm import Linf, Norm


@registry.register_attack
class FGSM:
    metadata = InferenceAttackMetadata(
        name="FGSM",
        stage=PluginStatus.INCUBATING,
        reference="""
            Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy.
            Explaining and Harnessing Adversarial Examples.
            In Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015), San Diego, USA, May 2015.
            https://arxiv.org/abs/1412.6572
            """,
        implementation_reference="""
            CleverHans FastGradientMethod.
            https://github.com/cleverhans-lab/cleverhans/blob/master/cleverhans/tf2/attacks/fast_gradient_method.py
            """,
    )

    def __init__(
        self,
        loss_fn: Optional[torch.nn.Module] = None,
        epsilon: float = 0.1,
        domain: Optional[Tuple[float, float]] = None,
        norm: Norm = Linf,
        targeted: bool = False,
        clip_grad: bool = False,
    ) -> None:
        self.loss_fn = loss_fn or torch.nn.CrossEntropyLoss()
        self.epsilon = epsilon
        self.domain = domain
        self.norm = norm
        self.targeted = targeted
        self.clip_grad = clip_grad

    def _resolve_targets(
        self, logits: torch.Tensor, targets: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if targets is not None:
            return targets
        if self.targeted:
            raise ValueError("Targeted FGSM requires target labels.")
        if logits.ndim < 2:
            raise ValueError(
                "FGSM can only infer labels from logits with shape [batch, classes]."
            )
        return logits.detach().argmax(dim=1)

    def _zero_clipped_grads(
        self, inputs: torch.Tensor, grad: torch.Tensor
    ) -> torch.Tensor:
        if self.domain is None or not self.clip_grad:
            return grad

        lower, upper = self.domain
        zeros = torch.zeros_like(grad)
        grad = torch.where((inputs <= lower) & (grad < 0), zeros, grad)
        grad = torch.where((inputs >= upper) & (grad > 0), zeros, grad)
        return grad

    def run(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        config: Config,
    ) -> torch.Tensor:
        with temporary_model_state(model, config.device, config.dtype) as state:
            inputs = inputs.to(device=config.device, dtype=config.dtype)
            if targets is not None:
                targets = targets.to(device=config.device)

            inputs_adv = inputs.detach().clone().requires_grad_(True)

            logits = model(inputs_adv)
            targets = self._resolve_targets(logits, targets)
            model.zero_grad()
            loss = self.loss_fn(logits, targets)
            if loss.ndim > 0:
                loss = loss.sum()
            if self.targeted:
                loss = -loss
            loss.backward()
            grad = inputs_adv.grad
            if grad is None:
                raise RuntimeError("FGSM failed to obtain gradients for the input.")
            grad = self._zero_clipped_grads(inputs_adv, grad)

            perturbation = self.norm.dual_dx(grad) * self.epsilon
            inputs_adv = inputs_adv + perturbation
            if self.domain is not None:
                inputs_adv = torch.clamp(
                    inputs_adv, min=self.domain[0], max=self.domain[1]
                )

        return inputs_adv.detach().to(device=state.device, dtype=state.dtype)
