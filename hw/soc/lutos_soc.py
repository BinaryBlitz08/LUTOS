"""LUTOS SoC: a litex_sim SimSoC (VexRiscv + DRAM + UART + timer) with the LUTX
accelerator attached, for full-system simulation in Verilator.

Build / run (needs LiteX + a rv32 GCC in PATH):
    ~/lutos-env/bin/python -m hw.soc.lutos_soc --build --run

Until the Phase-3 datapath lands, LUTX is the CSR/bus shell from lutx_core.py;
the behavioural model used for kernel/scheduling work is the functional
emulator in sim/emu.
"""

from __future__ import annotations

import argparse

from .lutx_core import add_lutx


def build_soc(build=False, run=False, **kwargs):
    from litex.tools.litex_sim import SimSoC, SimConfig, Builder, sim_args
    import litex.tools.litex_sim as ls

    class LutosSimSoC(SimSoC):
        def __init__(self, **kw):
            super().__init__(**kw)
            add_lutx(self, name="lutx")

    soc = LutosSimSoC(**kwargs)
    builder = Builder(soc, csr_csv="build/sim/csr.csv")
    sim_config = SimConfig()
    sim_config.add_module("serial2console", "serial")
    builder.build(build=build, run=run, sim_config=sim_config)
    return soc


def build_infer_soc(build=False, run=False):
    """litex_sim SoC with the real LUTX inference core attached to the bus."""
    from litex.tools.litex_sim import SimSoC, SimConfig, Builder
    from .lutx_infer_core import add_lutx_infer

    class LutosInferSoC(SimSoC):
        def __init__(self, **kw):
            super().__init__(**kw)
            add_lutx_infer(self, name="lutx")

    soc = LutosInferSoC(with_sdram=True)
    builder = Builder(soc, csr_csv="build/sim/csr.csv")
    sim_config = SimConfig()
    sim_config.add_module("serial2console", "serial")
    builder.build(build=build, run=run, sim_config=sim_config)
    return soc


def export_lutx_verilog(path="build/lutx.v"):
    """Emit standalone LUTX core Verilog (no SoC, no rv32 GCC needed)."""
    import os
    from migen.fhdl.verilog import convert
    from litex.soc.interconnect.csr import CSRStorage, CSRStatus
    from .lutx_core import LUTX

    core = LUTX()
    # collect CSR/bus/irq signals as the conversion boundary
    ios = {core.irq}
    ios |= set(core.bus.flatten())
    for n in dir(core):
        obj = getattr(core, n, None)
        if isinstance(obj, (CSRStorage, CSRStatus)):
            sig = getattr(obj, "storage", None)
            if sig is None:
                sig = getattr(obj, "status", None)
            if sig is not None:
                ios.add(sig)
            if hasattr(obj, "re"):
                ios.add(obj.re)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    convert(core, ios=ios, name="lutx").write(path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--verilog", action="store_true",
                    help="export standalone LUTX core Verilog and exit")
    ap.add_argument("--infer", action="store_true",
                    help="build the SoC with the real LUTX inference core")
    args, _ = ap.parse_known_args()
    if args.verilog:
        export_lutx_verilog()
        return
    if args.infer:
        build_infer_soc(build=args.build, run=args.run)
        return
    build_soc(build=args.build, run=args.run)


if __name__ == "__main__":
    main()
