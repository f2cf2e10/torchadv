# torchadv

PyTorch-first adversarial robustness primitives with a lightweight plugin architecture.

`torchadv` is an experimental toolkit for building, registering, and running adversarial attacks and defenses in ordinary PyTorch projects. It is intentionally low-level: bring your own model, tensors, dataloaders, training loop, and evaluation code.

## Status

This project is pre-1.0 and experimental. APIs, defaults, and built-in plugin names may change while the core contracts settle.

The current focus is:

- A small, predictable attack and defense interface.
- A registry for built-in and third-party plugins.
- Clear plugin lifecycle stages: incubating, stable, and deprecated.
- Reference implementations that are easy to inspect and test.


## Why torchadv?

`torchadv` is built around a lean architecture, not a large experiment framework.

- Small PyTorch-native attack and defense contracts.
- Plugin registration, discovery, and lifecycle metadata.
- Bring-your-own training loops, metrics, logging, and benchmarks.
- Method taxonomy kept in metadata and docs, not forced into class hierarchy.


## Install

From a local checkout:

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

Some examples may need extra packages such as `torchvision`. See [Examples](examples/README.md).

## Quick Start: FGSM

```python
import torch

from torchadv import Config, load_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

model = model.to(device=device, dtype=dtype)
model.eval()

inputs = inputs.to(device=device, dtype=dtype)
targets = targets.to(device=device)

attack_cls = load_attack("FGSM")
attack = attack_cls(epsilon=0.25, domain=(0.0, 1.0))

adv_inputs = attack.run(
    model=model,
    inputs=inputs,
    targets=targets,
    config=Config(device=device, dtype=dtype),
)
```

For untargeted FGSM, `targets` may be `None`; the attack will infer labels from
the model predictions, following the CleverHans convention for avoiding label
leaking. For targeted FGSM, pass `targeted=True` when constructing the attack and
provide explicit target labels.

```python
targeted_attack = attack_cls(epsilon=0.25, domain=(0.0, 1.0), targeted=True)
adv_inputs = targeted_attack.run(model, inputs, target_labels, config)
```

The intended shape is simple: `torchadv` provides the attack object and execution contract; your project controls the model, data, training loop, metrics, logging, and checkpoints.


## Plugin Model

Plugins declare metadata and implement one of the supported interfaces:

- Inference-time attacks.
- Training-time attacks.
- Inference-time defenses.
- Training-time defenses.

Inference-time and training-time attacks share the same batch-level `run(...)`
shape; their phase is metadata. Training defenses also operate at the batch
level and return the batch the caller should train on.

Built-in plugins are registered when their modules are imported. External packages can expose plugins through entry points.


## Built-in Plugins

Current built-ins are experimental unless documented otherwise:

- `FGSM`: incubating.
- `PGD`: incubating.
- `adversarial_training`: incubating defense.


## Project Scope

This repository owns:

- Attack and defense interfaces.
- Plugin metadata, registry, and discovery.
- Small reference implementations.
- Minimal examples showing direct PyTorch integration.

This repository does not aim to own:

- Full experiment runners.
- Large logging/configuration frameworks.
- Benchmark orchestration.
- Dataset/model zoos.

Those can be built on top of `torchadv` in companion projects.

## Roadmap


## Contributing


## Citation


## License

`torchadv` is distributed under the MIT License. See [LICENSE](LICENSE).
