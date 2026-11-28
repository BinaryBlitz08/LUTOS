"""LiteX wrapper for lutx_train_top: LUTX training as a SoC peripheral.

CSRs the kernel programs (start, desc_addr, busy, done) plus a Wishbone bus
master LUTX uses to DMA the layer in and write back the updated weights/momentum
and input gradients.  The compute is the verified RTL; this only adapts the
simple stb/ack memory port to LiteX Wishbone and the control pins to CSRs.
"""

from __future__ import annotations

import os

try:
    from migen import Module, Signal, Instance, ClockSignal, ResetSignal
    from litex.soc.interconnect.csr import AutoCSR, CSRStorage, CSRStatus
    from litex.soc.interconnect import wishbone
    _HAVE_LITEX = True
except Exception:
    _HAVE_LITEX = False
    Module = object; AutoCSR = object

RTL = os.path.join(os.path.dirname(__file__), "..", "lutx", "rtl")


class LUTXTrain(Module, AutoCSR):
    def __init__(self, platform):
        if not _HAVE_LITEX:
            raise RuntimeError("LiteX/Migen not available")
        for v in ("sigmoid_rom.v", "lutx_pe_bwd.v", "lutx_layer_bwd.v",
                  "lutx_update.v", "lutx_train_top.v"):
            platform.add_source(os.path.join(RTL, v))

        self.start     = CSRStorage(1, description="write 1 to run one layer step")
        self.desc_addr = CSRStorage(32)
        self.busy      = CSRStatus(1)
        self.done      = CSRStatus(1)
        self.bus       = wishbone.Interface(data_width=32, adr_width=30)

        start_pulse = Signal()
        busy_w = Signal(); done_w = Signal()
        mem_stb = Signal(); mem_we = Signal()
        mem_adr = Signal(32); mem_dat_w = Signal(32)

        self.comb += start_pulse.eq(self.start.re & self.start.storage[0])
        self.specials += Instance(
            "lutx_train_top",
            p_MAXN=2048, p_AW=16,
            i_clk=ClockSignal(), i_rst=ResetSignal(),
            i_start=start_pulse, i_desc_addr=self.desc_addr.storage,
            o_busy=busy_w, o_done=done_w,
            o_mem_stb=mem_stb, o_mem_we=mem_we,
            o_mem_adr=mem_adr, o_mem_dat_w=mem_dat_w,
            i_mem_ack=self.bus.ack, i_mem_dat_r=self.bus.dat_r,
        )
        self.comb += [
            self.busy.status.eq(busy_w), self.done.status.eq(done_w),
            self.bus.cyc.eq(mem_stb), self.bus.stb.eq(mem_stb),
            self.bus.we.eq(mem_we), self.bus.adr.eq(mem_adr[2:]),
            self.bus.dat_w.eq(mem_dat_w), self.bus.sel.eq(0xF),
        ]


def add_lutx_train(soc, name="lutxt"):
    core = LUTXTrain(soc.platform)
    setattr(soc.submodules, name, core)
    soc.bus.add_master(name=name + "_dma", master=core.bus)
    return core
