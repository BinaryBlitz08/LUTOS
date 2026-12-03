"""Discretized-accuracy push for the LUT network, with k=2 fixed.

Two levers, neither of which changes the neuron fan-in (k=2), the layer widths,
or the deployed model / hardware contract (discretization is still T = 1 iff
w >= 0, inference is still the same binary-LUT datapath):

  1. Thermometer input encoding with configurable thresholds -- richer input
     features at the same neuron count, so inference latency is unchanged.
  2. Sigmoid sharpness annealing -- train the relaxed net with q = sigmoid(beta*w)
     and ramp beta up over training. As beta grows, the relaxed net converges
     onto the discrete net, so the ~1 pp relaxed->discrete gap closes. beta only
     affects training; the saved weights deploy unchanged at beta=1.

Plus a cosine LR schedule and a longer budget. We select and save the epoch with
the best *discrete* validation accuracy (the metric we actually ship).

    python -m eval.train_accuracy --thresholds 0.2 0.4 0.6 0.8 \
           --epochs 60 --beta-max 6 --save eval/results/full_best_params.npz
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from model.config import NetConfig
from model.data import load_mnist
from model.reference.lut_net import BilinearLUTNet


def discrete_acc(net, x_bits, y):
    return float((net.forward_discrete(x_bits) == y).mean())


def relaxed_acc(net, x, y, beta):
    c = 0
    for i in range(0, x.shape[0], 1000):
        xb = torch.from_numpy(x[i:i + 1000]).float()
        p = net.forward_relaxed(xb, beta).argmax(1).numpy()
        c += int((p == y[i:i + 1000]).sum())
    return c / x.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8],
                    help="thermometer thresholds; one input plane per threshold")
    ap.add_argument("--layers", type=int, nargs="+", default=[2000, 2000, 2000, 2000])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--beta-start", type=float, default=1.0)
    ap.add_argument("--beta-max", type=float, default=6.0)
    ap.add_argument("--beta-warmup", type=float, default=0.8,
                    help="fraction of epochs over which beta ramps to beta-max")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=str, default=None)
    args = ap.parse_args()

    thr = sorted(args.thresholds)
    d = load_mnist(scaled=False, thermometer=thr)
    cfg = NetConfig(name="full_acc", num_inputs=d["num_bits"],
                    layers=tuple(args.layers), num_classes=10,
                    temperature=4.0, wiring_seed=1234)
    assert d["num_bits"] == cfg.num_inputs

    torch.manual_seed(args.seed)
    net = BilinearLUTNet(cfg)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    x, y = d["x_train"], d["y_train"]
    nb = x.shape[0]

    def beta_at(ep):
        if args.beta_warmup <= 0:
            return args.beta_max
        frac = min(1.0, ep / (args.epochs * args.beta_warmup))
        return args.beta_start + (args.beta_max - args.beta_start) * frac

    print(f"[acc] {len(thr)} thresholds {thr} -> {cfg.num_inputs} input bits, "
          f"layers {cfg.layers}, {cfg.num_neurons} neurons, {args.epochs} epochs, "
          f"beta {args.beta_start}->{args.beta_max}")
    t0 = time.time()
    best = {"disc": -1.0, "ep": -1, "beta": None, "tts": None, "w": None}
    for ep in range(args.epochs):
        beta = beta_at(ep)
        for g in opt.param_groups:                 # cosine LR
            g["lr"] = 0.5 * args.lr * (1 + math.cos(math.pi * ep / args.epochs))
        order = rng.permutation(nb)
        for i in range(0, nb - args.batch + 1, args.batch):
            idx = order[i:i + args.batch]
            xb = torch.from_numpy(x[idx]).float()
            yb = torch.from_numpy(y[idx])
            loss = F.cross_entropy(net.forward_relaxed(xb, beta), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 3 == 2 or ep == args.epochs - 1:
            dacc = discrete_acc(net, d["x_val"], d["y_val"])
            racc = relaxed_acc(net, d["x_val"], d["y_val"], beta)
            tag = ""
            if dacc > best["disc"]:
                best.update(disc=dacc, ep=ep, beta=beta,
                            w=[l.w.detach().cpu().numpy().copy() for l in net.layers])
                tag = "  *best"
            print(f"  ep {ep:2d}  beta {beta:4.2f}  val disc {dacc*100:5.2f}%  "
                  f"relaxed {racc*100:5.2f}%  ({time.time()-t0:.0f}s){tag}")

    # restore best-discrete weights, report test
    with torch.no_grad():
        for l, w in zip(net.layers, best["w"]):
            l.w.copy_(torch.from_numpy(w))
    test_disc = discrete_acc(net, d["x_test"], d["y_test"])
    test_rel = relaxed_acc(net, d["x_test"], d["y_test"], 1.0)
    print(f"\n=== best @ epoch {best['ep']} (beta {best['beta']:.2f}) ===")
    print(f"  val   discrete : {best['disc']*100:.2f}%")
    print(f"  TEST  discrete : {test_disc*100:.2f}%")
    print(f"  TEST  relaxed  : {test_rel*100:.2f}%  (beta=1, deployed form)")
    print(f"  discretization drop (relaxed->discrete) : {(test_rel-test_disc)*100:.2f} pp")

    if args.save:
        np.savez(args.save, thresholds=np.array(thr),
                 **{f"w{i}": w for i, w in enumerate(best["w"])})
        print(f"  saved best params -> {args.save}")


if __name__ == "__main__":
    main()
