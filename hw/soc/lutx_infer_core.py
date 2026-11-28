"""LiteX wrapper for the hand-written LUTX inference top (hw/lutx/rtl).

Presents the LUTX inference engine as a SoC peripheral: CSRs the CPU programs
(start, model_desc, in_addr, out_addr, busy, done) and a Wishbone bus master
that LUTX uses to DMA the model/image from DRAM and write the prediction back.
The compute is the verified Verilog; this only adapts its simple stb/ack memory
port to LiteX Wishbone and its control pins to CSRs.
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


class LUTXInfer(Module, AutoCSR):
    def __init__(self, platform):
        if not _HAVE_LITEX:
            raise RuntimeError("LiteX/Migen not available")
        for v in ("lutx_layer_infer.v", "lutx_infer_top.v"):
            platform.add_source(os.path.join(RTL, v))

        self.start      = CSRStorage(1, description="write 1 to launch inference")
        self.model_desc = CSRStorage(32)
        self.in_addr    = CSRStorage(32)
        self.out_addr   = CSRStorage(32)
        self.busy       = CSRStatus(1)
        self.done       = CSRStatus(1)
        self.bus        = wishbone.Interface(data_width=32, adr_width=30)

        start_pulse = Signal()
        busy_w = Signal(); done_w = Signal()
        mem_stb = Signal(); mem_we = Signal()
        mem_adr = Signal(32); mem_dat_w = Signal(32)

        self.comb += start_pulse.eq(self.start.re & self.start.storage[0])
        self.specials += Instance(
            "lutx_infer_top",
            p_MAXN=2048, p_AW=16,
            i_clk=ClockSignal(), i_rst=ResetSignal(),
            i_start=start_pulse,
            i_model_desc=self.model_desc.storage,
            i_in_addr=self.in_addr.storage,
            i_out_addr=self.out_addr.storage,
            o_busy=busy_w, o_done=done_w,
            o_mem_stb=mem_stb, o_mem_we=mem_we,
            o_mem_adr=mem_adr, o_mem_dat_w=mem_dat_w,
            i_mem_ack=self.bus.ack, i_mem_dat_r=self.bus.dat_r,
        )
        self.comb += [
            self.busy.status.eq(busy_w),
            self.done.status.eq(done_w),
            self.bus.cyc.eq(mem_stb),
            self.bus.stb.eq(mem_stb),
            self.bus.we.eq(mem_we),
            self.bus.adr.eq(mem_adr[2:]),      # byte address -> word address
            self.bus.dat_w.eq(mem_dat_w),
            self.bus.sel.eq(0xF),
        ]


def add_lutx_infer(soc, name="lutx"):
    core = LUTXInfer(soc.platform)
    setattr(soc.submodules, name, core)
    soc.bus.add_master(name=name + "_dma", master=core.bus)
    return core
