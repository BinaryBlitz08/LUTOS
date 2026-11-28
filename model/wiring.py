"""Fixed random sparse wiring for a LUT network.

Every neuron in layer L reads two signals from layer L-1 (layer 0 reads from
the input bits).  The two source indices per neuron are drawn uniformly at
random from a seeded RNG, generated ONCE and then frozen in the model spec so
that the float reference (L0), the fixed-point golden model (L1) and the RTL
(L3) are wired identically.  Self-pairs (a == b) are avoided when the source
layer has more than one signal.
"""

from __future__ import annotations

import numpy as np

from .config import NetConfig


def build_wiring(cfg: NetConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a list (one per layer) of (idx_a, idx_b) int arrays of shape (N,)."""
    rng = np.random.default_rng(cfg.wiring_seed)
    wiring = []
    prev_width = cfg.num_inputs
    for n in cfg.layers:
        idx_a = rng.integers(0, prev_width, size=n, dtype=np.int64)
        idx_b = rng.integers(0, prev_width, size=n, dtype=np.int64)
        if prev_width > 1:
            # resample collisions so each neuron reads two distinct signals
            clash = idx_a == idx_b
            while clash.any():
                idx_b[clash] = rng.integers(0, prev_width, size=int(clash.sum()),
                                            dtype=np.int64)
                clash = idx_a == idx_b
        wiring.append((idx_a, idx_b))
        prev_width = n
    return wiring
