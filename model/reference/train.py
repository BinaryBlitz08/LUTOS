"""L0 training + evaluation: trains the float reference and reports the three
accuracy numbers the proposal's Phase 0 requires:

    relaxed test accuracy, discretized test accuracy, and the discretization
    drop (relaxed - discretized).

Usage:
    python -m model.reference.train --config scaled --epochs 3
    python -m model.reference.train --config full  --epochs 5
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..config import CONFIGS
from ..data import load_mnist
from .lut_net import BilinearLUTNet


def _batches(x, y, bs, rng, shuffle=True):
    n = x.shape[0]
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n - bs + 1, bs):
        idx = order[i:i + bs]
        yield x[idx], y[idx]


@torch.no_grad()
def relaxed_accuracy(net, x, y, device, bs=1000):
    net.eval()
    correct = 0
    for i in range(0, x.shape[0], bs):
        xb = torch.from_numpy(x[i:i + bs]).float().to(device)
        pred = net.forward_relaxed(xb).argmax(1).cpu().numpy()
        correct += int((pred == y[i:i + bs]).sum())
    return correct / x.shape[0]


def discrete_accuracy(net, x, y, bs=2000):
    correct = 0
    for i in range(0, x.shape[0], bs):
        pred = net.forward_discrete(x[i:i + bs])
        correct += int((pred == y[i:i + bs]).sum())
    return correct / x.shape[0]


def train(cfg, epochs=None, device="cpu", seed=0, log_every=200,
          opt_name="adam", lr=None):
    epochs = epochs or cfg.epochs
    lr = lr if lr is not None else (0.01 if opt_name == "adam" else cfg.lr)
    scaled = cfg.num_inputs < 784
    data = load_mnist(scaled=scaled)
    assert data["num_bits"] == cfg.num_inputs, (
        f"config expects {cfg.num_inputs} input bits, data has {data['num_bits']}")

    torch.manual_seed(seed)
    net = BilinearLUTNet(cfg).to(device)
    if opt_name == "adam":
        opt = torch.optim.Adam(net.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=cfg.momentum)
    rng = np.random.default_rng(seed)

    x_tr, y_tr = data["x_train"], data["y_train"]
    history = []
    print(f"[L0] config={cfg.name} neurons={cfg.num_neurons} "
          f"inputs={cfg.num_inputs} epochs={epochs} bs={cfg.batch_size} "
          f"opt={opt_name} lr={lr} tau={cfg.temperature}")
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        step = 0
        for xb_np, yb_np in _batches(x_tr, y_tr, cfg.batch_size, rng):
            xb = torch.from_numpy(xb_np).float().to(device)
            yb = torch.from_numpy(yb_np).to(device)
            scores = net.forward_relaxed(xb)
            loss = F.cross_entropy(scores, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % log_every == 0:
                print(f"  ep{ep} step{step:5d}  loss={loss.item():.4f}")
        val = relaxed_accuracy(net, data["x_val"], data["y_val"], device)
        print(f"[L0] epoch {ep}: val(relaxed)={val*100:.2f}%  "
              f"({time.time()-t0:.1f}s)")
        history.append(val)

    relaxed = relaxed_accuracy(net, data["x_test"], data["y_test"], device)
    discrete = discrete_accuracy(net, data["x_test"], data["y_test"])
    print("\n=== Phase 0 results (L0 float reference) ===")
    print(f"  relaxed  test accuracy : {relaxed*100:.2f}%")
    print(f"  discrete test accuracy : {discrete*100:.2f}%")
    print(f"  discretization drop    : {(relaxed-discrete)*100:.2f} pp")
    return net, {"relaxed": relaxed, "discrete": discrete,
                 "drop": relaxed - discrete, "val_history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scaled", choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--save", default=None, help="path to save trained params (.npz)")
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    net, res = train(cfg, epochs=args.epochs, seed=args.seed,
                     opt_name=args.opt, lr=args.lr)
    if args.save:
        params = {f"w{i}": layer.w.detach().cpu().numpy()
                  for i, layer in enumerate(net.layers)}
        np.savez(args.save, **params)
        print(f"saved params -> {args.save}")


if __name__ == "__main__":
    main()
