"""cocotb: binary-inference truth-table lookup matches golden's corner indexing."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.triggers import Timer


@cocotb.test()
async def infer_tt_lookup(dut):
    # golden: sel = (a<<1)|b, tt column order [00,01,10,11]
    for tt in range(16):
        for a in (0, 1):
            for b in (0, 1):
                dut.tt.value = tt
                dut.a.value = a
                dut.b.value = b
                await Timer(1, units="ns")
                sel = (a << 1) | b
                exp = (tt >> sel) & 1
                assert int(dut.y.value) == exp, \
                    f"tt={tt:04b} a={a} b={b}: y={int(dut.y.value)} != {exp}"
    dut._log.info("infer: all 64 (tt,a,b) combinations bit-exact")
