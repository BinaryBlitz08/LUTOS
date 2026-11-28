"""cocotb: LUTX PE relaxed-forward RTL must match the golden forward exactly."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.triggers import Timer
import numpy as np

from model.golden.fixedpt import Rounder, fxmul, ACT_F, ONE_Q016
from model.golden.sigmoid_rom import sigmoid_q


def golden_y(w, a, b):
    """One-neuron golden forward (scalars), matching GoldenLUTNet.forward."""
    rnd = Rounder("nearest")
    q = sigmoid_q(np.array(w, dtype=np.int64))      # (4,) Q0.16
    q00, q01, q10, q11 = (int(x) for x in q)
    A = np.int64(a); B = np.int64(b)
    u = q00 + int(fxmul(A, np.int64(q10 - q00), ACT_F, rnd))
    v = q01 + int(fxmul(A, np.int64(q11 - q01), ACT_F, rnd))
    y = u + int(fxmul(B, np.int64(v - u), ACT_F, rnd))
    return int(np.clip(y, 0, ONE_Q016))


def _u(v, bits):
    return int(v) & ((1 << bits) - 1)


@cocotb.test()
async def pe_fwd_matches_golden(dut):
    rng = np.random.default_rng(1)
    N = 4000
    for _ in range(N):
        w = rng.integers(-32768, 32768, size=4)
        a = int(rng.integers(0, 65537))
        b = int(rng.integers(0, 65537))
        dut.w00.value = _u(w[0], 16); dut.w01.value = _u(w[1], 16)
        dut.w10.value = _u(w[2], 16); dut.w11.value = _u(w[3], 16)
        dut.a.value = a; dut.b.value = b
        await Timer(1, units="ns")
        got = int(dut.y.value)
        exp = golden_y(w, a, b)
        assert got == exp, f"w={list(w)} a={a} b={b}: RTL y={got} golden y={exp}"
    dut._log.info(f"pe_fwd: {N} random neurons bit-exact vs golden forward")
