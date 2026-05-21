import pytest

from torchadv.core import registry
from torchadv.core.interfaces import (
    Config,
    InferenceAttackMetadata,
    InferenceDefenseMetadata,
    TrainingAttackMetadata,
    TrainingDefenseMetadata,
)


@pytest.fixture()
def clean_registry():
    """Isolate registry mutations to each test case."""
    snapshot = registry._plugins.copy()
    registry._plugins.clear()
    try:
        yield
    finally:
        registry._plugins.clear()
        registry._plugins.update(snapshot)


def test_register_and_load_attacks_support_both_phases(clean_registry):
    class EvalAttack:
        metadata = InferenceAttackMetadata(
            name="dummy_eval_attack",
            reference="tests",
        )

        def run(self, model, inputs, targets, config: Config):  # pragma: no cover - structural only
            return inputs

    class TrainAttack:
        metadata = TrainingAttackMetadata(
            name="dummy_train_attack",
            reference="tests",
        )

        def run(self, model, inputs, targets, config):  # pragma: no cover - structural only
            return inputs

    registry.register_attack(EvalAttack)
    registry.register_attack(TrainAttack)

    assert registry.load_attack("dummy_eval_attack") is EvalAttack
    assert registry.load_attack("dummy_train_attack") is TrainAttack


def test_register_attack_enforces_required_entry_point(clean_registry):
    class MissingRun:
        metadata = InferenceAttackMetadata(
            name="missing_run_attack",
            reference="tests",
        )

    with pytest.raises(TypeError):
        registry.register_attack(MissingRun)

    class MissingRun:
        metadata = TrainingAttackMetadata(
            name="missing_run_training_attack",
            reference="tests",
        )

    with pytest.raises(TypeError):
        registry.register_attack(MissingRun)


def test_register_and_load_defenses_support_both_phases(clean_registry):
    class TrainDefense:
        metadata = TrainingDefenseMetadata(
            name="dummy_train_defense",
            reference="tests",
        )

        def run(self, model, inputs, targets, config):  # pragma: no cover - structural only
            return inputs, targets

    class EvalDefense:
        metadata = InferenceDefenseMetadata(
            name="dummy_eval_defense",
            reference="tests",
        )

        def run(self, model, inputs, targets, config: Config):  # pragma: no cover
            return inputs

    registry.register_defense(TrainDefense)
    registry.register_defense(EvalDefense)

    assert registry.load_defense("dummy_train_defense") is TrainDefense
    assert registry.load_defense("dummy_eval_defense") is EvalDefense


def test_register_defense_enforces_required_entry_point(clean_registry):
    class MissingRun:
        metadata = TrainingDefenseMetadata(
            name="missing_run_defense",
            reference="tests",
        )

    with pytest.raises(TypeError):
        registry.register_defense(MissingRun)


def test_load_helpers_reject_wrong_plugin_kind(clean_registry):
    class EvalDefense:
        metadata = InferenceDefenseMetadata(
            name="not_attack",
            reference="tests",
        )

        def run(self, model, inputs, targets, config: Config):  # pragma: no cover
            return inputs

    class EvalAttack:
        metadata = InferenceAttackMetadata(
            name="not_defense",
            reference="tests",
        )

        def run(self, model, inputs, targets, config: Config):  # pragma: no cover
            return inputs

    registry.register_defense(EvalDefense)
    registry.register_attack(EvalAttack)

    with pytest.raises(TypeError):
        registry.load_attack("not_attack")

    with pytest.raises(TypeError):
        registry.load_defense("not_defense")
