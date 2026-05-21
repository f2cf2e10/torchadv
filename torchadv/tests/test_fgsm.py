import torch
from torchadv.core import registry
from torchadv.core.interfaces import Config


def test_fgsm_generates_linf_bounded_adversary():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    fgsm = registry.load_attack("FGSM")
    attack = fgsm(loss_fn=torch.nn.CrossEntropyLoss(), epsilon=0.1, domain=(-1.0, 1.0))

    inputs = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([0])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv = attack.run(model, inputs, targets, config)

    diff = (adv - inputs).abs()
    assert torch.all(diff <= attack.epsilon + 1e-6)
    assert torch.all(adv <= attack.domain[1] + 1e-6)
    assert torch.all(adv >= attack.domain[0] - 1e-6)


def test_fgsm_can_infer_untargeted_labels_from_model_predictions():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    fgsm = registry.load_attack("FGSM")
    attack = fgsm(epsilon=0.1, domain=(-1.0, 1.0))
    inputs = torch.tensor([[0.5, -0.5]])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv = attack.run(model, inputs, None, config)

    assert adv.shape == inputs.shape


def test_fgsm_targeted_mode_requires_targets():
    model = torch.nn.Linear(2, 2)
    fgsm = registry.load_attack("FGSM")
    attack = fgsm(epsilon=0.1, targeted=True)
    inputs = torch.zeros(1, 2)
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    try:
        attack.run(model, inputs, None, config)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Targeted FGSM should require target labels when generating adversarial examples"
        )


def test_fgsm_uses_standard_cross_entropy_classification_semantics():
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(4, 3),
    )

    fgsm = registry.load_attack("FGSM")
    attack = fgsm(epsilon=0.05, domain=(0.0, 1.0))
    inputs = torch.rand(2, 1, 2, 2)
    targets = torch.tensor([0, 2], dtype=torch.long)
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv = attack.run(model, inputs, targets, config)

    assert adv.shape == inputs.shape
    assert adv.dtype == inputs.dtype


def test_fgsm_targeted_mode_moves_against_untargeted_direction():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    fgsm = registry.load_attack("FGSM")
    untargeted = fgsm(epsilon=0.1, domain=(-1.0, 1.0), targeted=False)
    targeted = fgsm(epsilon=0.1, domain=(-1.0, 1.0), targeted=True)
    inputs = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([0])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv_untargeted = untargeted.run(model, inputs, targets, config)
    adv_targeted = targeted.run(model, inputs, targets, config)

    assert torch.allclose(adv_untargeted - inputs, -(adv_targeted - inputs))


def test_fgsm_clip_grad_ignores_updates_that_push_past_domain_boundary():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    fgsm = registry.load_attack("FGSM")
    attack = fgsm(epsilon=0.1, domain=(0.0, 1.0), clip_grad=True)
    inputs = torch.tensor([[0.0, 1.0]])
    targets = torch.tensor([0])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)

    adv = attack.run(model, inputs, targets, config)

    assert torch.all(adv >= 0.0)
    assert torch.all(adv <= 1.0)
