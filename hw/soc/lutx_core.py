"""LiteX/Migen LUTX core — the accelerator's bus interface shell (Phase 2/3).

This exposes the full CSR register map and a Wishbone bus-master DMA port plus
one interrupt line, so the LiteX SoC builds, `litex_sim` boots, and the LUTOS
kernel's LUTX driver can be developed against real memory-mapped registers in
simulation.  The compute datapath (PE array, BRAM banks, overlay) is Phase 3;
until then CTRL.start simply pulses done, and the behavioural truth lives in
the golden model / functional emulator.

LiteX auto-maps these CSRs and generates `csr.h` for the kernel; the bare
offsets in hw/lutx/csr_map.py are the contract for the emulator and Renode.
"""

from __future__ import annotations

try:
    from migen import Module, Signal, If, Cat, C
    from litex.soc.interconnect.csr import AutoCSR, CSRStorage, CSRStatus
    from litex.soc.interconnect import wishbone
    from litex.soc.integration.doc import ModuleDoc
    _HAVE_LITEX = True
except Exception:                      # allows import without LiteX present
    _HAVE_LITEX = False
    Module = object
    AutoCSR = object


class LUTX(Module, AutoCSR):
    """LUTX accelerator CSR + bus shell."""

    def __init__(self, dram_port_adr_width=32):
        if not _HAVE_LITEX:
            raise RuntimeError("LiteX/Migen not available; use the functional "
                               "emulator (sim/emu) instead.")
        # ---- control / status ----
        self.ctrl        = CSRStorage(8, description="start[0], abort[1], mode[5:4]")
        self.status      = CSRStatus(32, description="busy[0], done[1], error[2], layer[15:8]")
        self.irq_en      = CSRStorage(3, description="done[0], error[1], chunk[2]")
        self.irq_stat    = CSRStatus(3, description="write-1-clear in RTL")
        # ---- job descriptor pointers ----
        self.model_desc  = CSRStorage(32)
        self.in_addr     = CSRStorage(32)
        self.out_addr    = CSRStorage(32)
        self.batch       = CSRStorage(16)
        self.layer_range = CSRStorage(32, description="last[31:16], first[15:0]")
        # ---- training hyperparameters (Q4.12) ----
        self.lr          = CSRStorage(16)
        self.momentum    = CSRStorage(16)
        # ---- overlay / versioning ----
        self.active_bank = CSRStorage(1)
        self.version     = CSRStorage(32)
        # ---- preemption context ----
        self.ctx_addr    = CSRStorage(32)
        self.ctx_cmd     = CSRStorage(2, description="1=save, 2=restore")
        # ---- performance counters ----
        self.cycles      = CSRStatus(32)
        self.stalls      = CSRStatus(32)

        # bus-master DMA port into DRAM + interrupt line
        self.bus = wishbone.Interface(data_width=32, adr_width=dram_port_adr_width)
        self.irq = Signal()

        # ---- placeholder control FSM (Phase 3 replaces with the real engine) ----
        busy = Signal()
        done = Signal()
        error = Signal()
        self.comb += self.status.status.eq(Cat(busy, done, error, C(0, 29)))
        self.sync += [
            If(self.ctrl.re & self.ctrl.storage[0],   # start bit written
               done.eq(1),                            # 1-cycle placeholder "done"
               self.cycles.status.eq(self.cycles.status + 1)),
            self.irq.eq(done & self.irq_en.storage[0]),
        ]


def add_lutx(soc, name="lutx", origin=None, irq=True):
    """Attach a LUTX core to a LiteX SoC and wire its DMA master + IRQ."""
    core = LUTX()
    setattr(soc.submodules, name, core)
    soc.bus.add_master(name=name + "_dma", master=core.bus)
    if irq and hasattr(soc, "irq"):
        soc.irq.add(name, use_loc_if_exists=True)
    return core
