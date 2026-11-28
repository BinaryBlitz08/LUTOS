"""Phase 2 (L2) functional-emulation checks: driving LUTX through its CSRs over
a DRAM model must reproduce the golden model exactly.

  1. inference  : engine predictions == GoldenLUTNet.forward_discrete.
  2. training   : one CSR-driven micro-batch == one golden train_step, with
                  parameters bit-identical and loss matching.
  3. hot-swap   : flipping ACTIVE_BANK selects a different committed model.
"""

from __future__ import annotations

import copy

import numpy as np

from model.config import NetConfig
from model.data import load_mnist
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import to_q, PARAM_F
from hw.lutx import csr_map as C
from sim.emu.memory import SocMemory
from sim.emu.driver import LutxDriver, place_model, pack_bits
from sim.emu.lutx_engine import LutxEngine

CFG = NetConfig(name="emu", num_inputs=196, layers=(128, 128, 60),
                num_classes=10, temperature=4.0, wiring_seed=11)
DESC = 0x40001000
DATA = 0x40010000
IN = 0x40200000
OUT = 0x40280000


def _clone(net):
    c = GoldenLUTNet(net.cfg, seed=0)
    c.w = [w.copy() for w in net.w]
    c.m = [m.copy() for m in net.m]
    return c


def _warm_net(seed=0, steps=20):
    """A net with a few training steps so truth tables aren't trivial."""
    net = GoldenLUTNet(CFG, seed=seed)
    d = load_mnist(scaled=True)
    for s in range(steps):
        xb = d["x_train"][s * 32:(s + 1) * 32]
        yb = d["y_train"][s * 32:(s + 1) * 32]
        net.train_step(xb, yb, lr=1.0, momentum=0.9)
    return net, d


def _write_inputs(mem, x):
    in_bytes = (CFG.num_inputs + 7) // 8
    for i in range(x.shape[0]):
        mem.write_u8(IN + i * in_bytes, np.packbits(x[i], bitorder="little"))
    return in_bytes


def test_infer_matches_golden():
    net, d = _warm_net()
    mem = SocMemory(0x400000, base=0x40000000)
    place_model(mem, net, DESC, DATA)
    x = d["x_test"][:64]
    _write_inputs(mem, x)

    drv = LutxDriver(LutxEngine(mem))
    cycles, _ = drv.infer(DESC, IN, OUT, batch=64, active_bank=0)
    pred = np.array([mem.read_u32(OUT + i * 4) for i in range(64)])

    ref = net.forward_discrete(x)
    assert np.array_equal(pred, ref), "engine inference != golden forward_discrete"
    print(f"[infer] 64 imgs match golden; cycle-model={cycles} "
          f"({cycles/64:.0f} cyc/img)")


def test_train_matches_golden():
    net, d = _warm_net()
    ref = _clone(net)
    xb, yb = d["x_train"][1000:1032], d["y_train"][1000:1032]
    ref_loss, _ = ref.train_step(xb, yb, lr=1.0, momentum=0.9)   # reference step

    mem = SocMemory(0x400000, base=0x40000000)
    place_model(mem, net, DESC, DATA)
    in_bytes = _write_inputs(mem, xb)
    mem.write_u8(IN + 32 * in_bytes, yb.astype(np.uint8))        # labels appended

    drv = LutxDriver(LutxEngine(mem))
    cycles, stalls = drv.train_micro_batch(
        DESC, IN, OUT, batch=32, lr_q=int(to_q(1.0, PARAM_F)),
        mom_q=int(to_q(0.9, PARAM_F)))
    eng_loss = np.frombuffer(mem.read_bytes(OUT, 4), dtype=np.float32)[0]

    # parameters written back to DRAM must equal the reference step, bit-for-bit
    for li in range(len(CFG.layers)):
        n = CFG.layers[li]
        from sim.emu.descriptor import read_layout
        lay = read_layout(mem, DESC)
        w = mem.read_i16(lay.layers[li].params_addr, n * 4).reshape(n, 4)
        assert np.array_equal(w, ref.w[li]), f"layer {li} params differ"
    assert abs(float(eng_loss) - ref_loss) < 1e-5
    print(f"[train] params bit-identical to golden step; loss "
          f"{eng_loss:.4f} vs {ref_loss:.4f}; cycle-model={cycles} stalls={stalls}")


def test_hotswap_bank_select():
    netA, d = _warm_net(seed=0)
    netB, _ = _warm_net(seed=3)                 # a different committed model
    mem = SocMemory(0x400000, base=0x40000000)
    layout, _ = place_model(mem, netA, DESC, DATA)
    # commit netB's tables into bank B
    tts = netB.truth_tables()
    for li, L in enumerate(layout.layers):
        mem.write_u8(L.bankB_addr, pack_bits(tts[li]))

    x = d["x_test"][:64]
    _write_inputs(mem, x)
    drv = LutxDriver(LutxEngine(mem))
    drv.infer(DESC, IN, OUT, batch=64, active_bank=0)
    predA = np.array([mem.read_u32(OUT + i * 4) for i in range(64)])
    drv.infer(DESC, IN, OUT, batch=64, active_bank=1)
    predB = np.array([mem.read_u32(OUT + i * 4) for i in range(64)])

    assert np.array_equal(predA, netA.forward_discrete(x))
    assert np.array_equal(predB, netB.forward_discrete(x))
    assert not np.array_equal(predA, predB), "bank flip had no effect"
    print(f"[hot-swap] bank A and bank B select distinct models "
          f"({(predA != predB).sum()}/64 preds differ)")


if __name__ == "__main__":
    test_infer_matches_golden()
    test_train_matches_golden()
    test_hotswap_bank_select()
    print("\nOK: LUTX functional emulator matches the golden model over the CSR "
          "interface (infer, train, hot-swap).")
