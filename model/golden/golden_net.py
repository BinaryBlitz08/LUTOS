"""L1: the bit-exact fixed-point golden model of one LUTX training step.

This mirrors the float reference (model/reference/lut_net.py) but every value is
a fixed-point integer and every lossy operation goes through the rounding modes
in fixedpt.py.  It is the arithmetic contract the LUTX RTL must match in Phase 3.

Split of labour (matching the proposal): the soft-LUT forward, the hand-derived
backward and the SGD+momentum update all run in fixed point here (the LUTX
datapath); only the softmax cross-entropy loss and its 10 output gradients are
computed in float (the VexRiscv "software" side), then quantized and loss-scaled
before they re-enter the fixed-point backward.
"""

from __future__ import annotations

import numpy as np

from ..config import NetConfig
from ..wiring import build_wiring
from . import fixedpt as fp
from .fixedpt import ACT_F, PARAM_F, ONE_Q016, Rounder, fxmul, to_q, from_q
from .sigmoid_rom import sigmoid_q

ONE = ONE_Q016  # 1.0 in Q0.16


def _round_div(x, d):
    """Round-to-nearest integer division for signed x, positive int d."""
    x = np.asarray(x, dtype=np.int64)
    return np.where(x >= 0, (x + d // 2) // d, -((-x + d // 2) // d))


class GoldenLUTNet:
    def __init__(self, cfg: NetConfig, seed=0, rounding="nearest",
                 loss_scale_bits=6):
        self.cfg = cfg
        self.wiring = build_wiring(cfg)
        self.rnd = Rounder(rounding, seed=0xC0DE ^ seed)
        self.loss_scale_bits = loss_scale_bits      # power-of-two loss scale
        # parameters w and momentum m, per layer, Q4.12 signed, shape (N,4)
        rng = np.random.default_rng(seed)
        self.w = [fp.sat(to_q(rng.normal(0, 1, (n, 4)), PARAM_F), 16)
                  for n in cfg.layers]
        self.m = [np.zeros((n, 4), dtype=np.int64) for n in cfg.layers]

    # ------------------------------------------------------------ params ----
    def set_params_from_float(self, w_float_list):
        """Load parameters from a list of (N,4) float arrays (e.g. the L0 net)."""
        self.w = [fp.sat(to_q(w, PARAM_F), 16) for w in w_float_list]
        self.m = [np.zeros_like(wi) for wi in self.w]

    def params_float(self):
        return [from_q(wi, PARAM_F) for wi in self.w]

    # ------------------------------------------------------------ forward ---
    def forward(self, x_bits, cache=None):
        """x_bits: (B, num_inputs) in {0,1}. Returns last-layer y_raw (B, N_last).

        If `cache` (a list) is given, per-layer tensors needed for backward are
        appended to it.
        """
        act = (np.asarray(x_bits, dtype=np.int64) * ONE)   # {0,1} -> {0, 1.0}
        for li, (idx_a, idx_b) in enumerate(self.wiring):
            a = act[:, idx_a]                          # (B,N) Q0.16
            b = act[:, idx_b]
            q = sigmoid_q(self.w[li])                  # (N,4) Q0.16
            q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            d10 = q10 - q00                            # (N,) signed
            d11 = q11 - q01
            u = q00 + fxmul(a, d10, ACT_F, self.rnd)   # (B,N)
            v = q01 + fxmul(a, d11, ACT_F, self.rnd)
            y = u + fxmul(b, (v - u), ACT_F, self.rnd)
            y = np.clip(y, 0, ONE)
            if cache is not None:
                cache.append(dict(a=a, b=b, q=q, u=u, v=v, d10=d10, d11=d11,
                                  idx_a=idx_a, idx_b=idx_b, in_width=act.shape[1]))
            act = y
        return act

    def class_scores_float(self, y_last_raw):
        """Fixed-point last-layer activations -> float class scores (B, C)."""
        B = y_last_raw.shape[0]
        yf = from_q(y_last_raw, ACT_F)
        g = yf.reshape(B, self.cfg.num_classes, self.cfg.group_size).sum(axis=2)
        return g / self.cfg.temperature

    # ------------------------------------------------------------ one step --
    def train_step(self, x_bits, labels, lr=0.05, momentum=0.9,
                   apply_update=True):
        """Full fixed-point forward+backward+update on one micro-batch.

        Returns (loss_float, info). `info["grads"]` holds the per-layer (N,4)
        32-bit accumulators (grad * ONE * loss_scale).  With apply_update=False
        the parameters are left untouched (used by the gradient cross-check).
        """
        B = x_bits.shape[0]
        cache = []
        y_last = self.forward(x_bits, cache)

        # ---- float softmax cross-entropy (the VexRiscv software part) ----
        scores = self.class_scores_float(y_last)        # (B, C)
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probs = exp / exp.sum(axis=1, keepdims=True)
        onehot = np.zeros_like(probs)
        onehot[np.arange(B), labels] = 1.0
        loss = float(-np.log(probs[np.arange(B), labels] + 1e-12).mean())
        dscore = (probs - onehot) / B                   # (B, C)
        dy = dscore / self.cfg.temperature               # grad wrt each group sum
        # expand to each last-layer neuron, quantize + loss-scale -> grad Q0.16
        dy_full = np.repeat(dy, self.cfg.group_size, axis=1)   # (B, N_last)
        ls = 1 << self.loss_scale_bits
        g = np.round(dy_full * ONE * ls).astype(np.int64)      # grad Q0.16, scaled

        # ---- fixed-point backward through layers (last -> first) ----
        grads = [None] * len(self.wiring)
        stalls = 0
        for li in reversed(range(len(self.wiring))):
            c = cache[li]
            a, b, q = c["a"], c["b"], c["q"]
            q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            # input gradients
            dyda = fxmul(ONE - b, c["d10"], ACT_F, self.rnd) + \
                   fxmul(b, c["d11"], ACT_F, self.rnd)          # (B,N) Q0.16
            dydb = c["v"] - c["u"]
            ga = fxmul(g, dyda, ACT_F, self.rnd)                # grad Q0.16
            gb = fxmul(g, dydb, ACT_F, self.rnd)
            # parameter gradients: g * c_ij * q_ij(1-q_ij)
            c00 = fxmul(ONE - a, ONE - b, ACT_F, self.rnd)
            c01 = fxmul(ONE - a, b, ACT_F, self.rnd)
            c10 = fxmul(a, ONE - b, ACT_F, self.rnd)
            c11 = fxmul(a, b, ACT_F, self.rnd)
            sig = np.stack([fxmul(q00, ONE - q00, ACT_F, self.rnd),
                            fxmul(q01, ONE - q01, ACT_F, self.rnd),
                            fxmul(q10, ONE - q10, ACT_F, self.rnd),
                            fxmul(q11, ONE - q11, ACT_F, self.rnd)], axis=1)  # (N,4)
            gacc = np.empty((self.cfg.layers[li], 4), dtype=np.int64)
            for j, cij in enumerate((c00, c01, c10, c11)):
                per = fxmul(fxmul(g, cij, ACT_F, self.rnd), sig[:, j], ACT_F, self.rnd)
                gacc[:, j] = per.sum(axis=0)             # 32-bit accumulate over batch
            grads[li] = gacc

            # scatter-add input grads into previous layer's g buffer
            if li > 0:
                g_prev = np.zeros((B, c["in_width"]), dtype=np.int64)
                rows = np.arange(B)[:, None]
                np.add.at(g_prev, (rows, c["idx_a"][None, :]), ga)
                np.add.at(g_prev, (rows, c["idx_b"][None, :]), gb)
                # count scatter-add conflicts (two neurons sharing a source)
                idx = np.concatenate([c["idx_a"], c["idx_b"]])
                _, counts = np.unique(idx, return_counts=True)
                stalls += int((counts[counts > 1] - 1).sum())
                g = g_prev

        info = {"stalls": stalls, "grads": grads, "loss_scale": ls, "batch": B}
        if not apply_update:
            return loss, info

        # ---- SGD + momentum update in fixed point ----
        # gacc ~= grad(mean CE) * ONE_Q016 * loss_scale  (batch-mean already
        # folded into g via dscore/B, so do NOT divide by B again).  Convert
        # straight to a Q4.12 gradient: grad_q412 = gacc * 2^12 / (ONE * ls)
        #                                        = gacc / (16 * ls).
        # divisor is a power of two (16 * 2^loss_scale_bits), so the Q4.12
        # conversion is a right-shift that honours the rounding mode -- this is
        # the underflow-prone step where stochastic rounding (E2) pays off.
        shift = (ACT_F - PARAM_F) + self.loss_scale_bits     # = 4 + loss_scale_bits
        mu = to_q(momentum, PARAM_F)
        lr_q = to_q(lr, PARAM_F)
        for li in range(len(self.wiring)):
            grad_q412 = self.rnd.rshift(grads[li], shift)    # -> Q4.12
            self.m[li] = fxmul(mu, self.m[li], PARAM_F, self.rnd) + grad_q412
            upd = fxmul(lr_q, self.m[li], PARAM_F, self.rnd)
            self.w[li] = fp.sat(self.w[li] - upd, 16)
        return loss, info

    # ------------------------------------------------------------ discretize-
    def truth_tables(self):
        """Per-layer (N,4) uint8 truth tables: T_ij = 1 iff w_ij >= 0."""
        return [(wi >= 0).astype(np.uint8) for wi in self.w]

    def forward_discrete(self, x_bits):
        """Pure-Boolean inference -> predicted labels (identical rule to L0)."""
        tts = self.truth_tables()
        bits = np.asarray(x_bits, dtype=np.uint8)
        for (idx_a, idx_b), tt in zip(self.wiring, tts):
            a = bits[:, idx_a].astype(np.int64)
            b = bits[:, idx_b].astype(np.int64)
            sel = (a << 1) | b
            bits = np.take_along_axis(tt[None, :, :], sel[:, :, None], axis=2)[:, :, 0]
        B = bits.shape[0]
        grp = bits.reshape(B, self.cfg.num_classes, self.cfg.group_size).sum(axis=2)
        return grp.argmax(axis=1)
