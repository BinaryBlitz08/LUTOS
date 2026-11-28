"""Shared configuration for the LUTOS model layers (Phase 0 / Phase 1).

A LUT network is a stack of layers of 2-input soft-LUT neurons.  Each neuron
reads exactly two signals from the previous layer, chosen by a fixed random
sparse wiring that is generated once from `wiring_seed` and stored in the
model spec (so L0 float, L1 golden and later the RTL all use identical wiring).

The last layer's neurons are split evenly into `num_classes` groups; a class
score is the (temperature-scaled) sum of the activations in its group.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json


@dataclass
class NetConfig:
    name: str
    num_inputs: int              # input bits fed to layer 0
    layers: tuple[int, ...]      # neuron count per hidden/output layer
    num_classes: int = 10
    temperature: float = 4.0     # tau in the output head
    wiring_seed: int = 1234

    # training hyperparameters (frozen at L0, reused at L1)
    batch_size: int = 100
    epochs: int = 3
    lr: float = 1.0
    momentum: float = 0.9

    def __post_init__(self):
        if self.layers[-1] % self.num_classes != 0:
            raise ValueError(
                f"last layer {self.layers[-1]} must divide into "
                f"{self.num_classes} class groups")

    @property
    def group_size(self) -> int:
        return self.layers[-1] // self.num_classes

    @property
    def num_neurons(self) -> int:
        return sum(self.layers)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# The scaled config: small enough for cycle-exact L3 RTL runs, used here as the
# default so a full train/eval finishes quickly.  196 = 14x14 after 2x2 pooling.
SCALED = NetConfig(
    name="scaled",
    num_inputs=196,
    layers=(512, 512, 500),
    num_classes=10,
    temperature=4.0,
    batch_size=100,
    epochs=3,
    lr=1.0,
    momentum=0.9,
)

# The full config from the proposal: 784 inputs, 4x2000, 10x200 head.
FULL = NetConfig(
    name="full",
    num_inputs=784,
    layers=(2000, 2000, 2000, 2000),
    num_classes=10,
    temperature=4.0,
    batch_size=100,
    epochs=3,
    lr=1.0,
    momentum=0.9,
)

CONFIGS = {"scaled": SCALED, "full": FULL}
