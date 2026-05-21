import torch

from torchadv.utils.device import temporary_model_state


def test_temporary_model_state_restores_training_mode():
    model = torch.nn.Linear(2, 2)
    model.train()

    with temporary_model_state(model, torch.device("cpu"), torch.float32):
        assert not model.training

    assert model.training
