"""cocotb: LUTX SGD+momentum update RTL must match the golden optimizer exactly."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.triggers import Timer
import numpy as np

from model.golden.fixedpt import Rounder, fxmul, PARAM_F


def golden_update(gacc, m_old, w_old, mu, lr, shift):
    rnd = Rounder("nearest")
    grad_q412 = int(rnd.rshift(np.int64(gacc), shift))
    m_new = int(fxmul(np.int64(mu), np.int64(m_old), PARAM_F, rnd)) + grad_q412
    upd = int(fxmul(np.int64(lr), np.int64(m_new), PARAM_F, rnd))
    w_new = int(np.clip(w_old - upd, -32768, 32767))
    return m_new, w_new


def _u(v, bits):
    return int(v) & ((1 << bits) - 1)


def _s(sig, bits):
    v = int(sig.value)
    return v - (1 << bits) if v >= (1 << (bits - 1)) else v


@cocotb.test()
async def update_matches_golden(dut):
    rng = np.random.default_rng(3)
    N = 4000
    for _ in range(N):
        gacc = int(rng.integers(-(1 << 26), 1 << 26))
        m_old = int(rng.integers(-(1 << 20), 1 << 20))
        w_old = int(rng.integers(-32768, 32768))
        mu = int(rng.integers(0, 4096))       # 0..~1.0 in Q4.12
        lr = int(rng.integers(0, 8192))       # 0..~2.0 in Q4.12
        shift = int(rng.integers(5, 13))      # 4 + loss_scale_bits
        dut.gacc.value = _u(gacc, 32); dut.m_old.value = _u(m_old, 32)
        dut.w_old.value = _u(w_old, 16); dut.mu.value = _u(mu, 16)
        dut.lr.value = _u(lr, 16); dut.shift.value = shift
        await Timer(1, units="ns")
        em, ew = golden_update(gacc, m_old, w_old, mu, lr, shift)
        assert _s(dut.m_new, 32) == em, \
            f"m_new {_s(dut.m_new,32)} != {em} (gacc={gacc} m={m_old} mu={mu} sh={shift})"
        assert _s(dut.w_new, 16) == ew, \
            f"w_new {_s(dut.w_new,16)} != {ew} (w={w_old} lr={lr})"
    dut._log.info(f"update: {N} random params bit-exact vs golden SGD+momentum")
