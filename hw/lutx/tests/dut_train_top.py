"""cocotb: LUTX training top performs one on-chip training step for a layer
(backward + SGD/momentum update) bit-exact vs the golden per-layer backward +
optimizer.  A Python DRAM model serves LUTX's memory bus."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np

from model.config import NetConfig
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import to_q, PARAM_F, Rounder, fxmul, ACT_F, ONE_Q016
from model.golden.sigmoid_rom import sigmoid_q
from dut_update import golden_update

ONE = ONE_Q016


def golden_bwd_layer(w, idx_a, idx_b, ain, g):
    """One-sample golden per-layer backward; N,S inferred from the arrays."""
    N = w.shape[0]
    S = ain.shape[0]
    rnd = Rounder("nearest")
    q = sigmoid_q(w)
    q00, q01, q10, q11 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    d10 = q10 - q00; d11 = q11 - q01
    a = ain[idx_a]; b = ain[idx_b]
    u = q00 + fxmul(a, d10, ACT_F, rnd); v = q01 + fxmul(a, d11, ACT_F, rnd)
    dyda = fxmul(ONE - b, d10, ACT_F, rnd) + fxmul(b, d11, ACT_F, rnd)
    dydb = v - u
    ga = fxmul(g, dyda, ACT_F, rnd); gb = fxmul(g, dydb, ACT_F, rnd)
    cc = [fxmul(ONE - a, ONE - b, ACT_F, rnd), fxmul(ONE - a, b, ACT_F, rnd),
          fxmul(a, ONE - b, ACT_F, rnd), fxmul(a, b, ACT_F, rnd)]
    sg = [fxmul(q00, ONE - q00, ACT_F, rnd), fxmul(q01, ONE - q01, ACT_F, rnd),
          fxmul(q10, ONE - q10, ACT_F, rnd), fxmul(q11, ONE - q11, ACT_F, rnd)]
    gacc = np.zeros((N, 4), np.int64)
    for j in range(4):
        gacc[:, j] = fxmul(fxmul(g, cc[j], ACT_F, rnd), sg[j], ACT_F, rnd)
    gprev = np.zeros(S, np.int64)
    np.add.at(gprev, idx_a, ga); np.add.at(gprev, idx_b, gb)
    return gacc, gprev

S = 32           # previous-layer width (inputs to this layer)
N = 16           # neurons in this layer
SHIFT = 10       # 4 + loss_scale_bits
LR_Q = int(to_q(1.0, PARAM_F))
MOM_Q = int(to_q(0.9, PARAM_F))

DESC = 0x1000
CONN = 0x2000
WA = 0x3000
MA = 0x4000
AIN = 0x5000
GA = 0x6000
GPREV = 0x7000


def _u(v, bits):
    return int(v) & ((1 << bits) - 1)


async def dram_server(dut, mem):
    dut.mem_ack.value = 0
    acked = False
    while True:
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        if acked:
            dut.mem_ack.value = 0; acked = False; continue
        if int(dut.mem_stb.value) == 1:
            adr = int(dut.mem_adr.value)
            if int(dut.mem_we.value) == 1:
                mem[adr] = int(dut.mem_dat_w.value)
            else:
                dut.mem_dat_r.value = mem.get(adr, 0)
            dut.mem_ack.value = 1; acked = True


@cocotb.test()
async def train_top_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    mem = {}
    cocotb.start_soon(dram_server(dut, mem))

    rng = np.random.default_rng(42)
    cfg = NetConfig(name="tt", num_inputs=S, layers=(N,), num_classes=4,
                    wiring_seed=9)
    net = GoldenLUTNet(cfg, seed=1)
    idx_a, idx_b = net.wiring[0]
    w = net.w[0].copy()                        # (N,4) Q4.12
    m = rng.integers(-(1 << 14), 1 << 14, size=(N, 4)).astype(np.int64)
    ain = rng.integers(0, 65537, size=S).astype(np.int64)        # Q0.16
    g = rng.integers(-(1 << 18), 1 << 18, size=N).astype(np.int64)

    # ---- golden reference (B=1) ----
    gacc, gprev = golden_bwd_layer(w, idx_a, idx_b, ain, g)
    exp_w = np.zeros((N, 4), np.int64)
    exp_m = np.zeros((N, 4), np.int64)
    for n in range(N):
        for j in range(4):
            mn, wn = golden_update(int(gacc[n, j]), int(m[n, j]), int(w[n, j]),
                                   MOM_Q, LR_Q, SHIFT)
            exp_m[n, j] = mn; exp_w[n, j] = wn

    # ---- lay the layer into DRAM ----
    desc = [N, S, SHIFT, LR_Q, MOM_Q, CONN, WA, MA, AIN, GA, GPREV]
    for i, v in enumerate(desc):
        mem[DESC + i * 4] = _u(v, 32)
    for n in range(N):
        mem[CONN + n * 4] = (int(idx_a[n]) << 16) | int(idx_b[n])
        mem[WA + n * 8] = (_u(w[n, 1], 16) << 16) | _u(w[n, 0], 16)   # {w01,w00}
        mem[WA + n * 8 + 4] = (_u(w[n, 3], 16) << 16) | _u(w[n, 2], 16)  # {w11,w10}
        for j in range(4):
            mem[MA + n * 16 + j * 4] = _u(m[n, j], 32)
    for s in range(S):
        mem[AIN + s * 4] = _u(ain[s], 32)
    for n in range(N):
        mem[GA + n * 4] = _u(g[n], 32)

    # ---- run ----
    dut.start.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    dut.desc_addr.value = DESC
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(300000):
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        if int(dut.done.value):
            break
    else:
        assert False, "train_top never asserted done"

    # ---- check updated weights, momentum, and input gradients ----
    def s32(v):
        return v - (1 << 32) if v >= (1 << 31) else v

    bad = 0
    for n in range(N):
        plo = mem[WA + n * 8]; phi = mem[WA + n * 8 + 4]
        got_w = [plo & 0xFFFF, (plo >> 16) & 0xFFFF, phi & 0xFFFF, (phi >> 16) & 0xFFFF]
        got_w = [v - (1 << 16) if v >= (1 << 15) else v for v in got_w]
        for j in range(4):
            if got_w[j] != exp_w[n, j]:
                bad += 1
                if bad <= 5:
                    dut._log.error(f"w[{n},{j}] {got_w[j]} != {exp_w[n,j]}")
            gm = s32(mem[MA + n * 16 + j * 4])
            assert gm == exp_m[n, j], f"m[{n},{j}] {gm} != {exp_m[n,j]}"
    assert bad == 0, f"{bad} weight mismatches"
    for s in range(S):
        gp = s32(mem.get(GPREV + s * 4, 0))
        assert gp == int(gprev[s]), f"gprev[{s}] {gp} != {int(gprev[s])}"
    dut._log.info(f"train_top: layer step (N={N},S={S}) bit-exact vs golden "
                  f"(weights, momentum, input gradients)")
