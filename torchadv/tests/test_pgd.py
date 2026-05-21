import torch

from torchadv.core import registry
from torchadv.core.interfaces import Config


def test_pgd_generates_linf_bounded_adversary_with_defaults():
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(4, 3),
    )

    pgd = registry.load_attack("PGD")
    attack = pgd(epsilon=0.1, alpha=0.05, steps=2, domain=(0.0, 1.0))
    inputs = torch.rand(2, 1, 2, 2)
    targets = torch.tensor([0, 2], dtype=torch.long)
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv = attack.run(model, inputs, targets, config)

    diff = (adv - inputs).abs()
    assert adv.shape == inputs.shape
    assert torch.all(diff <= attack.epsilon + 1e-6)
    assert torch.all(adv <= attack.domain[1] + 1e-6)
    assert torch.all(adv >= attack.domain[0] - 1e-6)


def test_pgd_requires_targets():
    model = torch.nn.Linear(2, 2)
    pgd = registry.load_attack("PGD")
    attack = pgd(steps=1)
    inputs = torch.zeros(1, 2)
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    try:
        attack.run(model, inputs, None, config)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "PGD should require targets when generating adversarial examples"
        )


def test_pgd_supports_madrylab_parameter_aliases():
    pgd = registry.load_attack("PGD")
    attack = pgd(epsilon=0.1, a=0.02, k=7)

    assert attack.alpha == 0.02
    assert attack.steps == 7


def test_pgd_rejects_conflicting_step_size_aliases():
    pgd = registry.load_attack("PGD")

    try:
        pgd(alpha=0.01, a=0.02)
    except ValueError:
        pass
    else:
        raise AssertionError("PGD should reject conflicting alpha and a values")


def test_pgd_targeted_mode_moves_against_untargeted_direction():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    pgd = registry.load_attack("PGD")
    untargeted = pgd(
        epsilon=0.1,
        alpha=0.1,
        steps=1,
        domain=(-1.0, 1.0),
        targeted=False,
    )
    targeted = pgd(
        epsilon=0.1,
        alpha=0.1,
        steps=1,
        domain=(-1.0, 1.0),
        targeted=True,
    )
    inputs = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([0])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv_untargeted = untargeted.run(model, inputs, targets, config)
    adv_targeted = targeted.run(model, inputs, targets, config)

    assert torch.allclose(adv_untargeted - inputs, -(adv_targeted - inputs))


def test_pgd_metadata_tracks_madrylab_implementation_reference():
    pgd = registry.load_attack("PGD")

    assert "madrylab" in pgd.metadata.implementation_reference.lower()
