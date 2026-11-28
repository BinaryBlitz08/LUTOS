"""cocotb: LUTX PE backward RTL must match the golden backward exactly."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.triggers import Timer
import numpy as np

from model.golden.fixedpt import Rounder, fxmul, ACT_F, ONE_Q016

ONE = ONE_Q016


def golden_bwd(w, a, b, g):
    rnd = Rounder("nearest")
    from model.golden.sigmoid_rom import sigmoid_q
    q = sigmoid_q(np.array(w, dtype=np.int64))
    q00, q01, q10, q11 = (int(x) for x in q)
    A = np.int64(a); B = np.int64(b); G = np.int64(g)
    d10 = np.int64(q10 - q00); d11 = np.int64(q11 - q01)
    u = q00 + int(fxmul(A, d10, ACT_F, rnd))
    v = q01 + int(fxmul(A, d11, ACT_F, rnd))
    dyda = int(fxmul(np.int64(ONE - b), d10, ACT_F, rnd)) + \
        int(fxmul(B, d11, ACT_F, rnd))
    dydb = v - u
    ga = int(fxmul(G, np.int64(dyda), ACT_F, rnd))
    gb = int(fxmul(G, np.int64(dydb), ACT_F, rnd))
    c = [int(fxmul(np.int64(ONE - a), np.int64(ONE - b), ACT_F, rnd)),
         int(fxmul(np.int64(ONE - a), B, ACT_F, rnd)),
         int(fxmul(A, np.int64(ONE - b), ACT_F, rnd)),
         int(fxmul(A, B, ACT_F, rnd))]
    qv = [q00, q01, q10, q11]
    s = [int(fxmul(np.int64(x), np.int64(ONE - x), ACT_F, rnd)) for x in qv]
    p = [int(fxmul(int(fxmul(G, np.int64(c[i]), ACT_F, rnd)), np.int64(s[i]),
                   ACT_F, rnd)) for i in range(4)]
    return ga, gb, p


def _u(v, bits):
    return int(v) & ((1 << bits) - 1)


def _s(sig):
    v = int(sig.value)
    return v - (1 << 32) if v >= (1 << 31) else v


@cocotb.test()
async def pe_bwd_matches_golden(dut):
    rng = np.random.default_rng(2)
    N = 4000
    for _ in range(N):
        w = rng.integers(-32768, 32768, size=4)
        a = int(rng.integers(0, 65537))
        b = int(rng.integers(0, 65537))
        g = int(rng.integers(-(1 << 22), 1 << 22))
        dut.w00.value = _u(w[0], 16); dut.w01.value = _u(w[1], 16)
        dut.w10.value = _u(w[2], 16); dut.w11.value = _u(w[3], 16)
        dut.a.value = a; dut.b.value = b; dut.g.value = _u(g, 32)
        await Timer(1, units="ns")
        ega, egb, ep = golden_bwd(w, a, b, g)
        assert _s(dut.ga) == ega, f"ga {_s(dut.ga)} != {ega} (w={list(w)} a={a} b={b} g={g})"
        assert _s(dut.gb) == egb, f"gb {_s(dut.gb)} != {egb}"
        for i, name in enumerate(("p00", "p01", "p10", "p11")):
            got = _s(getattr(dut, name))
            assert got == ep[i], f"{name} {got} != {ep[i]} (w={list(w)} a={a} b={b} g={g})"
    dut._log.info(f"pe_bwd: {N} random neurons bit-exact vs golden backward")
