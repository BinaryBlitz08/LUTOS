"""Phase 6 accuracy push: train the full LUT net with 2-threshold thermometer
input encoding (1568 bits) instead of single 0.5 binarization (784 bits).
Thermometer coding gives the Boolean network more to work with and is the
proposal's accuracy lever.

    python -m eval.train_thermometer --epochs 40
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from model.config import NetConfig
from model.data import load_mnist
from model.reference.lut_net import BilinearLUTNet

THRESH = [0.33, 0.66]
CFG = NetConfig(name="full_therm", num_inputs=784 * len(THRESH),
                layers=(2000, 2000, 2000, 2000), num_classes=10,
                temperature=4.0, wiring_seed=1234)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()

    d = load_mnist(scaled=False, thermometer=THRESH)
    assert d["num_bits"] == CFG.num_inputs, (d["num_bits"], CFG.num_inputs)
    torch.manual_seed(0)
    net = BilinearLUTNet(CFG)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    x, y = d["x_train"], d["y_train"]
    print(f"[therm] {CFG.num_inputs} input bits, {CFG.num_neurons} neurons, "
          f"{args.epochs} epochs")
    t0 = time.time()
    for ep in range(args.epochs):
        order = rng.permutation(x.shape[0])
        for i in range(0, x.shape[0] - 100 + 1, 100):
            idx = order[i:i + 100]
            xb = torch.from_numpy(x[idx]).float()
            yb = torch.from_numpy(y[idx])
            loss = F.cross_entropy(net.forward_relaxed(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4 or ep == args.epochs - 1:
            acc = (net.forward_discrete(d["x_val"]) == d["y_val"]).mean()
            print(f"  epoch {ep}: val(discrete)={acc*100:.2f}%  ({time.time()-t0:.0f}s)")

    def rel(xx, yy):
        c = 0
        for i in range(0, xx.shape[0], 1000):
            p = net.forward_relaxed(torch.from_numpy(xx[i:i+1000]).float()).argmax(1).numpy()
            c += int((p == yy[i:i+1000]).sum())
        return c / xx.shape[0]
    relaxed = rel(d["x_test"], d["y_test"])
    discrete = (net.forward_discrete(d["x_test"]) == d["y_test"]).mean()
    print(f"\n=== thermometer full config ===")
    print(f"  relaxed  test accuracy : {relaxed*100:.2f}%")
    print(f"  discrete test accuracy : {discrete*100:.2f}%")
    print(f"  discretization drop    : {(relaxed-discrete)*100:.2f} pp")


if __name__ == "__main__":
    main()
