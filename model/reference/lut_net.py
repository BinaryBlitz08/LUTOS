"""L0: the bilinear 2-input soft-LUT network in PyTorch (float reference).

Each neuron holds four real parameters w00,w01,w10,w11.  Their corner
probabilities are q_ij = sigmoid(w_ij).  For two inputs a,b in [0,1]:

    y = q00(1-a)(1-b) + q01(1-a)b + q10 a(1-b) + q11 ab

computed as two nested linear interpolations (three multiply-adds), exactly the
form the LUTX datapath uses:

    u = q00 + a(q10 - q00)
    v = q01 + a(q11 - q01)
    y = u  + b(v  - u)

After training, T_ij = 1 iff q_ij >= 0.5 (iff w_ij >= 0) gives the 4-bit truth
table that the FPGA overlay stores, so the trained parameters are directly
deployable.  autograd handles the backward pass here; the hand-derived
gradients the hardware uses are cross-checked in tests/ against this module.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NetConfig
from ..wiring import build_wiring


class BilinearLUTLayer(nn.Module):
    def __init__(self, num_neurons: int, idx_a: np.ndarray, idx_b: np.ndarray):
        super().__init__()
        # w shape (N, 4) ordered [w00, w01, w10, w11]
        self.w = nn.Parameter(torch.empty(num_neurons, 4))
        nn.init.normal_(self.w, mean=0.0, std=1.0)
        self.register_buffer("idx_a", torch.from_numpy(idx_a.copy()))
        self.register_buffer("idx_b", torch.from_numpy(idx_b.copy()))

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        # x: (B, P_prev) in [0,1]. beta sharpens the corner sigmoid during
        # training (q = sigmoid(beta*w)); beta=1 is the deployed behaviour.
        a = x[:, self.idx_a]                      # (B, N)
        b = x[:, self.idx_b]                      # (B, N)
        q = torch.sigmoid(beta * self.w)          # (N, 4)
        q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        u = q00 + a * (q10 - q00)
        v = q01 + a * (q11 - q01)
        return u + b * (v - u)                    # (B, N) in [0,1]


class BilinearLUTNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        wiring = build_wiring(cfg)
        self.layers = nn.ModuleList(
            BilinearLUTLayer(n, ia, ib) for n, (ia, ib) in zip(cfg.layers, wiring))

    def forward_relaxed(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        """Return class scores (B, num_classes) from the relaxed (float) net.

        `beta` sharpens every neuron's corner sigmoid (q = sigmoid(beta*w)).
        Annealing beta upward during training pulls the relaxed net onto the
        discrete net (T = 1 iff w >= 0), closing the discretization gap without
        changing the deployed model. beta=1.0 is the reference/hardware form.
        """
        for layer in self.layers:
            x = layer(x, beta)
        return self._class_scores(x)

    def _class_scores(self, last: torch.Tensor) -> torch.Tensor:
        # split last layer into num_classes equal groups, sum each, scale by 1/tau
        B = last.shape[0]
        g = last.view(B, self.cfg.num_classes, self.cfg.group_size).sum(dim=2)
        return g / self.cfg.temperature

    def forward(self, x):
        return self.forward_relaxed(x)

    # ---- discretization -> binary truth tables ----
    @torch.no_grad()
    def truth_tables(self) -> list[np.ndarray]:
        """Per-layer (N,4) uint8 truth tables: T_ij = 1 iff w_ij >= 0."""
        return [(layer.w >= 0).to(torch.uint8).cpu().numpy() for layer in self.layers]

    @torch.no_grad()
    def forward_discrete(self, x_bits: np.ndarray) -> np.ndarray:
        """Pure-Boolean inference on binary inputs; returns predicted labels.

        Mirrors the FPGA binary-inference datapath: each neuron's output bit is
        T[a,b] (truth-table lookup), the class head is a per-group popcount, and
        the prediction is the argmax over class popcounts.
        """
        tts = self.truth_tables()
        bits = x_bits.astype(np.uint8)            # (B, P0) in {0,1}
        for layer, tt in zip(self.layers, tts):
            ia = layer.idx_a.cpu().numpy()
            ib = layer.idx_b.cpu().numpy()
            a = bits[:, ia]                        # (B, N)
            b = bits[:, ib]
            sel = (a.astype(np.int64) << 1) | b.astype(np.int64)  # corner 0..3
            # tt columns are [00,01,10,11] == index [0,1,2,3] == (a<<1)|b
            bits = np.take_along_axis(tt[None, :, :], sel[:, :, None], axis=2)[:, :, 0]
        # class head: popcount per group
        B = bits.shape[0]
        grp = bits.reshape(B, self.cfg.num_classes, self.cfg.group_size).sum(axis=2)
        return grp.argmax(axis=1)
