"""cocotb integration test: the backward layer engine (scatter-add path).
Over a micro-batch it must accumulate the four per-neuron parameter gradients
and scatter-add the input gradients into the previous layer, bit-exact with the
golden backward for a layer."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np

from model.config import NetConfig
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import Rounder, fxmul, ACT_F, ONE_Q016
from model.golden.sigmoid_rom import sigmoid_q

ONE = ONE_Q016
CFG = NetConfig(name="rtl_bwd", num_inputs=196, layers=(128, 128, 60),
                wiring_seed=23)
LI = 0
N = CFG.layers[LI]
S = CFG.num_inputs


def golden_layer_bwd(w, idx_a, idx_b, ain_samples, g_samples):
    rnd = Rounder("nearest")
    q = sigmoid_q(w)
    q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    d10 = q10 - q00; d11 = q11 - q01
    gacc = np.zeros((N, 4), dtype=np.int64)
    gprev = np.zeros(S, dtype=np.int64)
    for s in range(ain_samples.shape[0]):
        a = ain_samples[s][idx_a]; b = ain_samples[s][idx_b]; gg = g_samples[s]
        u = q00 + fxmul(a, d10, ACT_F, rnd); v = q01 + fxmul(a, d11, ACT_F, rnd)
        dyda = fxmul(ONE - b, d10, ACT_F, rnd) + fxmul(b, d11, ACT_F, rnd)
        dydb = v - u
        ga = fxmul(gg, dyda, ACT_F, rnd); gb = fxmul(gg, dydb, ACT_F, rnd)
        cc = [fxmul(ONE - a, ONE - b, ACT_F, rnd), fxmul(ONE - a, b, ACT_F, rnd),
              fxmul(a, ONE - b, ACT_F, rnd), fxmul(a, b, ACT_F, rnd)]
        sg = [fxmul(q00, ONE - q00, ACT_F, rnd), fxmul(q01, ONE - q01, ACT_F, rnd),
              fxmul(q10, ONE - q10, ACT_F, rnd), fxmul(q11, ONE - q11, ACT_F, rnd)]
        for j in range(4):
            gacc[:, j] += fxmul(fxmul(gg, cc[j], ACT_F, rnd), sg[j], ACT_F, rnd)
        np.add.at(gprev, idx_a, ga); np.add.at(gprev, idx_b, gb)
    return gacc, gprev


async def _load(dut, bank, addr, data):
    dut.load_en.value = 1; dut.load_bank.value = bank
    dut.load_addr.value = addr; dut.load_data.value = int(data) & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.load_en.value = 0


def _s32(x):
    return int(x) & 0xFFFFFFFF


@cocotb.test()
async def layer_bwd_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.load_en.value = 0; dut.start.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0

    net = GoldenLUTNet(CFG, seed=3)
    idx_a, idx_b = net.wiring[LI]
    w = net.w[LI]
    rng = np.random.default_rng(5)
    B = 4
    ain_s = rng.integers(0, ONE + 1, size=(B, S)).astype(np.int64)
    g_s = rng.integers(-(1 << 18), 1 << 18, size=(B, N)).astype(np.int64)

    # connectivity + params are constant across the batch -> load once
    for k in range(N):
        await _load(dut, 0, k, (int(idx_a[k]) << 16) | int(idx_b[k]))
        await _load(dut, 2, k, ((int(w[k, 1]) & 0xFFFF) << 16) | (int(w[k, 0]) & 0xFFFF))
        await _load(dut, 3, k, ((int(w[k, 3]) & 0xFFFF) << 16) | (int(w[k, 2]) & 0xFFFF))
    for s in range(B):                       # accumulate over the micro-batch
        for k in range(S):
            await _load(dut, 1, k, int(ain_s[s, k]))
        for k in range(N):
            await _load(dut, 4, k, _s32(g_s[s, k]))
        dut.num_neurons.value = N
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        for _ in range(N + 3):          # deterministic run length (race-free)
            await RisingEdge(dut.clk)

    exp_gacc, exp_gprev = golden_layer_bwd(w, idx_a, idx_b, ain_s, g_s)

    got_gacc = np.zeros((N, 4), dtype=np.int64)
    for k in range(N):
        for j in range(4):
            dut.rd_bank.value = j + 1; dut.rd_addr.value = k
            await Timer(1, units="ns")
            v = int(dut.rd_data.value)
            got_gacc[k, j] = v - (1 << 32) if v >= (1 << 31) else v
    got_gprev = np.zeros(S, dtype=np.int64)
    for k in range(S):
        dut.rd_bank.value = 0; dut.rd_addr.value = k
        await Timer(1, units="ns")
        v = int(dut.rd_data.value)
        got_gprev[k] = v - (1 << 32) if v >= (1 << 31) else v

    assert np.array_equal(got_gacc, exp_gacc), \
        f"param-grad accumulators differ: {int((got_gacc!=exp_gacc).sum())} of {N*4}"
    assert np.array_equal(got_gprev, exp_gprev), \
        f"scatter-added input grads differ: {int((got_gprev!=exp_gprev).sum())} of {S}"
    dut._log.info(f"layer_bwd: {B}-sample batch, {N} neurons: param grads + "
                  f"scatter-add input grads bit-exact vs golden")
