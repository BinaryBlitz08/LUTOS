"""Helper to build + run a cocotb/Verilator test for a LUTX RTL module.

Used by the pytest wrappers (test_*.py).  The cocotb coroutines live in the
dut_*.py modules so pytest doesn't try to collect them directly.
"""

from __future__ import annotations

import os
import shutil

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RTL = os.path.join(REPO, "hw", "lutx", "rtl")


def run(toplevel, test_module, sources, mem_files=()):
    from cocotb_tools.runner import get_runner
    build_dir = os.path.join(REPO, "build", "cocotb", toplevel)
    test_dir = os.path.dirname(__file__)
    os.makedirs(build_dir, exist_ok=True)
    for m in mem_files:                      # $readmemh resolves at the sim cwd (test_dir)
        shutil.copy(os.path.join(RTL, m), os.path.join(build_dir, m))
        shutil.copy(os.path.join(RTL, m), os.path.join(test_dir, m))
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[os.path.join(RTL, s) for s in sources],
        hdl_toplevel=toplevel,
        build_dir=build_dir,
        build_args=["-CFLAGS", "-std=c++17",
                    "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-UNUSEDSIGNAL"],
        always=True,
    )
    runner.test(hdl_toplevel=toplevel, test_module=test_module,
                test_dir=os.path.dirname(__file__),
                extra_env={"PYTHONPATH": REPO})
