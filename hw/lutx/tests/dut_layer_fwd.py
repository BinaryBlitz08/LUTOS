"""cocotb integration test: the relaxed-forward layer engine, chained across
layers, reproduces golden fixed-point forward activations bit-for-bit."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np

from model.config import NetConfig
from model.data import load_mnist
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import Rounder, fxmul, ACT_F, ONE_Q016
from model.golden.sigmoid_rom import sigmoid_q

CFG = NetConfig(name="rtl_fwd", num_inputs=196, layers=(128, 128, 60),
                num_classes=10, wiring_seed=19)


def golden_layer_fwd(w, idx_a, idx_b, ain):
    rnd = Rounder("nearest")
    q = sigmoid_q(w)
    q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a = ain[idx_a]; b = ain[idx_b]
    u = q00 + fxmul(a, q10 - q00, ACT_F, rnd)
    v = q01 + fxmul(a, q11 - q01, ACT_F, rnd)
    y = u + fxmul(b, v - u, ACT_F, rnd)
    return np.clip(y, 0, ONE_Q016).astype(np.int64)


async def _load(dut, bank, addr, data):
    dut.load_en.value = 1
    dut.load_bank.value = bank
    dut.load_addr.value = addr
    dut.load_data.value = int(data) & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.load_en.value = 0


async def _run_layer(dut, w, idx_a, idx_b, ain):
    n = len(idx_a)
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    for k in range(n):
        await _load(dut, 0, k, (int(idx_a[k]) << 16) | int(idx_b[k]))
        lo = (int(w[k, 1]) & 0xFFFF) << 16 | (int(w[k, 0]) & 0xFFFF)
        hi = (int(w[k, 3]) & 0xFFFF) << 16 | (int(w[k, 2]) & 0xFFFF)
        await _load(dut, 2, k, lo)
        await _load(dut, 3, k, hi)
    for k in range(len(ain)):
        await _load(dut, 1, k, int(ain[k]))
    dut.num_neurons.value = n
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    while not int(dut.done.value):
        await RisingEdge(dut.clk)
    out = np.zeros(n, dtype=np.int64)
    for k in range(n):
        dut.rd_addr.value = k
        await Timer(1, units="ns")
        out[k] = int(dut.rd_data.value)
    return out


@cocotb.test()
async def layer_fwd_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.load_en.value = 0; dut.start.value = 0

    net = GoldenLUTNet(CFG, seed=2)
    d = load_mnist(scaled=True)

    for img in range(2):
        ain = d["x_test"][img].astype(np.int64) * ONE_Q016   # bits -> Q0.16
        for li, (idx_a, idx_b) in enumerate(net.wiring):
            out = await _run_layer(dut, net.w[li], idx_a, idx_b, ain)
            exp = golden_layer_fwd(net.w[li], idx_a, idx_b, ain)
            assert np.array_equal(out, exp), \
                f"img{img} layer{li}: {int((out!=exp).sum())} activation mismatches"
            ain = exp
    dut._log.info("layer_fwd: 2 images x 3 layers of Q0.16 activations bit-exact")
