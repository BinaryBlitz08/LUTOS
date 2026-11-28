"""Cross-checks that tie the L1 golden model to the L0 float reference.

1. forward fidelity : golden fixed-point class scores track the float net's.
2. gradient fidelity: the hand-derived fixed-point backward matches PyTorch
   autograd on identical parameters (validates both the math and the arithmetic).

These are the checks that let us trust the golden model as the arithmetic
contract before any RTL exists.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from model.config import NetConfig
from model.data import load_mnist
from model.reference.lut_net import BilinearLUTNet
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import ONE_Q016

CFG = NetConfig(name="tiny", num_inputs=196, layers=(128, 128, 60),
                num_classes=10, temperature=4.0, wiring_seed=7)


def _setup():
    torch.manual_seed(0)
    net = BilinearLUTNet(CFG)
    golden = GoldenLUTNet(CFG, seed=0, rounding="nearest", loss_scale_bits=6)
    # copy the float net's parameters into the golden model (Q4.12)
    golden.set_params_from_float([l.w.detach().numpy() for l in net.layers])
    data = load_mnist(scaled=True)
    xb = data["x_test"][:64]
    yb = data["y_test"][:64]
    return net, golden, xb, yb


def test_forward_fidelity():
    net, golden, xb, yb = _setup()
    with torch.no_grad():
        sf = net.forward_relaxed(torch.from_numpy(xb).float()).numpy()
    sg = golden.class_scores_float(golden.forward(xb))
    err = np.abs(sf - sg)
    print(f"[forward] class-score max abs err = {err.max():.4e}")
    # fixed-point Q0.16 + PWL sigmoid: scores agree to a few 1e-3
    assert err.max() < 5e-3


def test_gradient_fidelity():
    net, golden, xb, yb = _setup()
    # torch autograd gradient of mean CE loss wrt each layer's w
    scores = net.forward_relaxed(torch.from_numpy(xb).float())
    loss = F.cross_entropy(scores, torch.from_numpy(yb))
    net.zero_grad()
    loss.backward()
    torch_grads = [l.w.grad.detach().numpy() for l in net.layers]

    gloss, info = golden.train_step(xb, yb, apply_update=False)
    ls, B = info["loss_scale"], info["batch"]
    # gacc ~= grad(mean CE) * ONE * loss_scale
    golden_grads = [g / (ONE_Q016 * ls) for g in info["grads"]]

    print(f"[grad] torch loss={loss.item():.4f}  golden loss={gloss:.4f}")
    for li, (tg, gg) in enumerate(zip(torch_grads, golden_grads)):
        cos = float((tg.ravel() @ gg.ravel()) /
                    (np.linalg.norm(tg) * np.linalg.norm(gg) + 1e-30))
        rel = np.linalg.norm(gg - tg) / (np.linalg.norm(tg) + 1e-30)
        print(f"  layer{li}: cos={cos:.4f}  rel_err={rel:.4f}  "
              f"|torch|={np.linalg.norm(tg):.3e} |golden|={np.linalg.norm(gg):.3e}")
        assert cos > 0.99, f"layer {li} gradient direction off (cos={cos})"
        assert rel < 0.15, f"layer {li} gradient magnitude off (rel={rel})"


if __name__ == "__main__":
    test_forward_fidelity()
    test_gradient_fidelity()
    print("\nOK: golden model matches float reference (forward + gradients).")
