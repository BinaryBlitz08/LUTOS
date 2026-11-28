"""L1 training: train an MNIST LUT network entirely in the fixed-point golden
model, from random init, and report the proposal's fixed-point metrics:

    relaxed / discretized accuracy in fixed point, the fixed-point gap vs. the
    L0 float ceiling, and (E2) the effect of nearest vs. stochastic rounding.

Usage:
    python -m model.golden.train --config scaled --epochs 8
    python -m model.golden.train --config scaled --epochs 8 --rounding stochastic
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..config import CONFIGS
from ..data import load_mnist
from .golden_net import GoldenLUTNet


def _batches(x, y, bs, rng):
    order = rng.permutation(x.shape[0])
    for i in range(0, x.shape[0] - bs + 1, bs):
        idx = order[i:i + bs]
        yield x[idx], y[idx]


def relaxed_acc(net, x, y, bs=2000):
    correct = 0
    for i in range(0, x.shape[0], bs):
        s = net.class_scores_float(net.forward(x[i:i + bs]))
        correct += int((s.argmax(1) == y[i:i + bs]).sum())
    return correct / x.shape[0]


def discrete_acc(net, x, y, bs=2000):
    correct = 0
    for i in range(0, x.shape[0], bs):
        correct += int((net.forward_discrete(x[i:i + bs]) == y[i:i + bs]).sum())
    return correct / x.shape[0]


def train(cfg, epochs=8, rounding="nearest", loss_scale_bits=6, seed=0,
          log_every=200):
    data = load_mnist(scaled=(cfg.num_inputs < 784))
    net = GoldenLUTNet(cfg, seed=seed, rounding=rounding,
                       loss_scale_bits=loss_scale_bits)
    rng = np.random.default_rng(seed)
    x_tr, y_tr = data["x_train"], data["y_train"]
    print(f"[L1] config={cfg.name} neurons={cfg.num_neurons} rounding={rounding} "
          f"loss_scale=2^{loss_scale_bits} lr={cfg.lr} mom={cfg.momentum} "
          f"bs={cfg.batch_size}")
    t0 = time.time()
    total_stall, total_busy = 0, 0
    for ep in range(epochs):
        step = 0
        for xb, yb in _batches(x_tr, y_tr, cfg.batch_size, rng):
            loss, info = net.train_step(xb, yb, lr=cfg.lr, momentum=cfg.momentum)
            total_stall += info["stalls"]
            total_busy += cfg.num_neurons
            step += 1
            if step % log_every == 0:
                print(f"  ep{ep} step{step:5d}  loss={loss:.4f}")
        val = relaxed_acc(net, data["x_val"], data["y_val"])
        print(f"[L1] epoch {ep}: val(relaxed,fixed-pt)={val*100:.2f}%  "
              f"({time.time()-t0:.1f}s)")

    relaxed = relaxed_acc(net, data["x_test"], data["y_test"])
    discrete = discrete_acc(net, data["x_test"], data["y_test"])
    stall_frac = total_stall / max(total_busy, 1)
    print("\n=== Phase 1 results (L1 fixed-point golden model) ===")
    print(f"  relaxed  test accuracy : {relaxed*100:.2f}%")
    print(f"  discrete test accuracy : {discrete*100:.2f}%")
    print(f"  discretization drop    : {(relaxed-discrete)*100:.2f} pp")
    print(f"  scatter-add stall frac : {stall_frac*100:.1f}% of neuron-ops")
    return net, {"relaxed": relaxed, "discrete": discrete,
                 "drop": relaxed - discrete, "stall_frac": stall_frac}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scaled", choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--rounding", default="nearest",
                    choices=["nearest", "stochastic"])
    ap.add_argument("--loss-scale-bits", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(CONFIGS[args.config], epochs=args.epochs, rounding=args.rounding,
          loss_scale_bits=args.loss_scale_bits, seed=args.seed)


if __name__ == "__main__":
    main()
