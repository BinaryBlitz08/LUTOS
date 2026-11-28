"""cocotb engine-level check: the single-neuron RTL datapath (backward PE +
accumulators + SGD/momentum update) reproduces one golden parameter update for
a neuron over a micro-batch, bit-for-bit."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

from dut_pe_bwd import golden_bwd
from dut_update import golden_update


def _u(v, bits):
    return int(v) & ((1 << bits) - 1)


def _s(sig, bits):
    v = int(sig.value)
    return v - (1 << bits) if v >= (1 << (bits - 1)) else v


async def _one_batch(dut, rng, B, shift, mu, lr):
    w = rng.integers(-20000, 20000, size=4)
    m = rng.integers(-(1 << 14), 1 << 14, size=4)
    samples = [(int(rng.integers(0, 65537)), int(rng.integers(0, 65537)),
                int(rng.integers(-(1 << 20), 1 << 20))) for _ in range(B)]

    # ---- drive RTL ----
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    dut.load.value = 1
    dut.w0_in.value = _u(w[0], 16); dut.w1_in.value = _u(w[1], 16)
    dut.w2_in.value = _u(w[2], 16); dut.w3_in.value = _u(w[3], 16)
    dut.m0_in.value = _u(m[0], 32); dut.m1_in.value = _u(m[1], 32)
    dut.m2_in.value = _u(m[2], 32); dut.m3_in.value = _u(m[3], 32)
    await RisingEdge(dut.clk)
    dut.load.value = 0
    dut.sample_valid.value = 1
    for (a, b, g) in samples:
        dut.a.value = a; dut.b.value = b; dut.g.value = _u(g, 32)
        await RisingEdge(dut.clk)
    dut.sample_valid.value = 0
    dut.commit.value = 1
    dut.shift.value = shift; dut.mu.value = _u(mu, 16); dut.lr.value = _u(lr, 16)
    await RisingEdge(dut.clk)
    dut.commit.value = 0
    await RisingEdge(dut.clk)

    # ---- golden reference ----
    acc = [0, 0, 0, 0]
    for (a, b, g) in samples:
        _, _, p = golden_bwd(w, a, b, g)
        for j in range(4):
            acc[j] += p[j]
    exp_w, exp_m = [], []
    for j in range(4):
        mn, wn = golden_update(acc[j], int(m[j]), int(w[j]), mu, lr, shift)
        exp_m.append(mn); exp_w.append(wn)

    got_w = [_s(dut.w0, 16), _s(dut.w1, 16), _s(dut.w2, 16), _s(dut.w3, 16)]
    got_m = [_s(dut.m0, 32), _s(dut.m1, 32), _s(dut.m2, 32), _s(dut.m3, 32)]
    assert got_w == exp_w, f"w {got_w} != {exp_w} (init w={list(w)})"
    assert got_m == exp_m, f"m {got_m} != {exp_m}"


@cocotb.test()
async def neuron_batch_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.sample_valid.value = 0; dut.load.value = 0; dut.commit.value = 0
    rng = np.random.default_rng(7)
    for _ in range(200):
        B = int(rng.integers(1, 33))
        await _one_batch(dut, rng, B, shift=10, mu=3686, lr=4096)
    dut._log.info("neuron: 200 micro-batch updates bit-exact vs golden step")
