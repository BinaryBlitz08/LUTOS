"""cocotb coroutine: LUTX sigmoid_rom RTL must match golden sigmoid_q exactly."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.triggers import Timer
import numpy as np

from model.golden.sigmoid_rom import sigmoid_q


def _to_u16(signed_val):
    return int(signed_val) & 0xFFFF


@cocotb.test()
async def sigmoid_matches_golden(dut):
    rng = np.random.default_rng(0)
    # sweep the full Q4.12 domain densely + random samples
    sweep = list(range(-32768, 32768, 37)) + \
        list(rng.integers(-32768, 32768, size=2000))
    mism = 0
    for w in sweep:
        dut.w.value = _to_u16(w)
        await Timer(1, units="ns")
        got = int(dut.q.value)
        exp = int(sigmoid_q(np.int64(w)))
        if got != exp:
            mism += 1
            if mism <= 5:
                dut._log.error(f"w={w}: RTL q={got} golden q={exp}")
        assert got == exp, f"sigmoid mismatch at w={w}: {got} != {exp}"
    dut._log.info(f"sigmoid_rom: {len(sweep)} points bit-exact vs golden")
