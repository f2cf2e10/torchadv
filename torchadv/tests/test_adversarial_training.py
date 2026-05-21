import torch

from torchadv.core import registry
from torchadv.core.interfaces import Config
from torchadv.plugins.incubating.defenses.adversarial_training import (
    AdversarialTrainingDefense,
    AdversarialTrainingDefenseConfig,
)


def test_adversarial_training_defense_mixes_clean_and_adversarial_by_default():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)
    defense = AdversarialTrainingDefense(
        AdversarialTrainingDefenseConfig(
            attack_name="FGSM",
            attack_factory=lambda metadata: registry.load_attack(metadata.name)(
                epsilon=0.1, domain=(-1.0, 1.0)
            ),
        )
    )
    inputs = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([0])

    batch_inputs, batch_targets = defense.run(model, inputs, targets, config)

    assert batch_inputs.shape[0] == 2 * inputs.shape[0]
    assert batch_targets.tolist() == [0, 0]
    assert torch.allclose(batch_inputs[:1], inputs)
    assert not torch.allclose(batch_inputs[1:], inputs)


def test_adversarial_training_defense_can_return_adversarial_only_batch():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    config = Config(device=torch.device("cpu"), dtype=torch.float32)
    defense = AdversarialTrainingDefense(
        AdversarialTrainingDefenseConfig(
            attack_name="FGSM",
            attack_factory=lambda metadata: registry.load_attack(metadata.name)(
                epsilon=0.1, domain=(-1.0, 1.0)
            ),
            mix_clean_adv=False,
        )
    )
    inputs = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([0])

    batch_inputs, batch_targets = defense.run(model, inputs, targets, config)

    assert batch_inputs.shape == inputs.shape
    assert batch_targets.shape == targets.shape
    assert not torch.allclose(batch_inputs, inputs)


def test_adversarial_training_metadata_tracks_cleverhans_implementation_reference():
    assert "cleverhans" in AdversarialTrainingDefense.metadata.implementation_reference.lower()
