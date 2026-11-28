"""CPython LUTX server for Renode functional emulation (L2).

Renode's embedded IronPython can't run NumPy, so the heavy math stays in
CPython.  The Renode peripheral (lutx_peripheral.py) ships a job as:
  * the CSR register values, and
  * a snapshot of the DRAM regions the job touches (descriptor, params, overlay
    banks, input buffer), discovered from the descriptor header.
This server loads them into a SocMemory, runs the LutxEngine (the Phase-1
golden model behind the CSRs), and returns the dirtied regions (outputs, and
for training the updated params) for Renode to write back.  A `--selftest`
proves the region-snapshot contract reproduces a direct emulator run.
"""

from __future__ import annotations

import struct

import numpy as np

from hw.lutx import csr_map as C
from sim.emu.memory import SocMemory
from sim.emu.lutx_engine import LutxEngine
from sim.emu.descriptor import read_layout


def run_job(regs, regions, dram_base=0x40000000, dram_size=0x400000):
    """regs: {csr_offset: value}; regions: list[(addr, bytes)].

    Returns list[(addr, bytes)] of regions changed by the job.
    """
    mem = SocMemory(dram_size, base=dram_base)
    for addr, data in regions:
        mem.write_bytes(addr, data)
    eng = LutxEngine(mem)
    eng.reg.update(regs)
    mode = (regs[C.CTRL] & C.CTRL_MODE_MASK) >> C.CTRL_MODE_SHIFT
    eng._run(mode)

    out = []
    batch = regs[C.BATCH]
    layout = read_layout(mem, regs[C.MODEL_DESC])
    if mode == C.MODE_INFER:
        out.append((regs[C.OUT_ADDR], mem.read_bytes(regs[C.OUT_ADDR], batch * 4)))
    else:
        out.append((regs[C.OUT_ADDR], mem.read_bytes(regs[C.OUT_ADDR], 4)))
        for L in layout.layers:                      # updated w (i16) + momentum (i32)
            out.append((L.params_addr,
                        mem.read_bytes(L.params_addr, L.width * 8 + L.width * 16)))
    # engine status/counters piggyback as a pseudo-region at a reserved key
    status = struct.pack("<4I", eng.reg[C.STATUS], eng.reg[C.IRQ_STAT],
                         eng.reg[C.CYCLES], eng.reg[C.STALLS])
    out.append(("STATUS", status))
    return out


def _selftest():
    from model.config import NetConfig
    from model.data import load_mnist
    from model.golden.golden_net import GoldenLUTNet
    from sim.emu.driver import place_model
    cfg = NetConfig(name="srv", num_inputs=196, layers=(96, 96, 40),
                    num_classes=10, wiring_seed=5)
    net = GoldenLUTNet(cfg, seed=1)
    d = load_mnist(scaled=True)
    DESC, DATA, IN, OUT = 0x40001000, 0x40010000, 0x40200000, 0x40280000

    # reference: direct emulator run
    mem = SocMemory(0x400000); layout, end = place_model(mem, net, DESC, DATA)
    x = d["x_test"][:32]
    inb = (cfg.num_inputs + 7) // 8
    for i in range(32):
        mem.write_u8(IN + i * inb, np.packbits(x[i], bitorder="little"))
    ref_eng = LutxEngine(mem)
    ref_eng.reg.update({C.MODEL_DESC: DESC, C.IN_ADDR: IN, C.OUT_ADDR: OUT,
                        C.BATCH: 32, C.ACTIVE_BANK: 0})
    ref_eng._run(C.MODE_INFER)
    ref = [mem.read_u32(OUT + i * 4) for i in range(32)]

    # server path: snapshot the regions a peripheral would ship
    regions = [(DESC, mem.read_bytes(DESC, 0x200)),
               (IN, mem.read_bytes(IN, 32 * inb))]
    for L in layout.layers:
        regions.append((L.bankA_addr, mem.read_bytes(L.bankA_addr, (L.width * 4 + 7)//8)))
    regs = {C.CTRL: C.ctrl_word(C.MODE_INFER), C.MODEL_DESC: DESC, C.IN_ADDR: IN,
            C.OUT_ADDR: OUT, C.BATCH: 32, C.ACTIVE_BANK: 0, C.VERSION: 0}
    out = dict(run_job(regs, regions))
    got = list(np.frombuffer(out[OUT], dtype="<u4"))
    assert got == ref, "server region-snapshot run != direct emulator run"
    print(f"[renode-server] selftest OK: 32 predictions reproduced "
          f"via region snapshot ({len(regions)} regions shipped)")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Run with --selftest. Socket server entry: see sim/renode/README.md")
