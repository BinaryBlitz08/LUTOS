"""Host-side LUTX driver + DRAM model placement for the functional emulator.

The driver mirrors what the LUTOS kernel's `drivers/lutx.c` will do: program the
CSRs for a job, start it, and poll STATUS to completion (the emulator runs jobs
synchronously inside csr_write, so polling returns immediately).  `place_model`
is the data half of model_create: it lays a model out in DRAM and writes the
descriptor.
"""

from __future__ import annotations

import numpy as np

from model.golden.golden_net import GoldenLUTNet
from hw.lutx import csr_map as C
from .descriptor import ModelLayout, LayerLayout
from .lutx_engine import LutxEngine


def _align(x, a=16):
    return (x + a - 1) & ~(a - 1)


class Bump:
    """Trivial bump allocator over a DRAM window."""
    def __init__(self, start):
        self.p = _align(start)

    def alloc(self, nbytes):
        a = self.p
        self.p = _align(a + nbytes)
        return a


def pack_bits(tt):
    return np.packbits(tt.reshape(-1).astype(np.uint8), bitorder="little")


def place_model(mem, net: GoldenLUTNet, desc_addr, data_start, version=1,
                active_bank=0):
    """Write `net` into DRAM starting at data_start; descriptor at desc_addr.

    Both overlay banks are initialised to the net's current discretization.
    Returns the ModelLayout (also written to DRAM) and the next free address.
    """
    cfg = net.cfg
    bump = Bump(data_start)
    tts = net.truth_tables()
    layers = []
    for li, n in enumerate(cfg.layers):
        params_addr = bump.alloc(n * 8 + n * 16)         # w (i16) + momentum (i32)
        bankA = bump.alloc((n * 4 + 7) // 8)
        bankB = bump.alloc((n * 4 + 7) // 8)
        act = bump.alloc(n * 2)                          # placeholder act scratch
        grad = bump.alloc(n * 4 * 4)                     # 32-bit grad accumulators
        mem.write_i16(params_addr, net.w[li].reshape(-1))
        mem.write_i32(params_addr + n * 8, net.m[li].reshape(-1))
        mem.write_u8(bankA, pack_bits(tts[li]))
        mem.write_u8(bankB, pack_bits(tts[li]))
        layers.append(LayerLayout(n, params_addr, bankA, bankB, act, grad))
    layout = ModelLayout(cfg=cfg, version=version, active_bank=active_bank,
                         layers=layers)
    mem.write_bytes(desc_addr, layout.pack())
    return layout, bump.p


class LutxDriver:
    def __init__(self, engine: LutxEngine):
        self.e = engine

    def _wait(self):
        # emulator completes synchronously; real driver would poll/IRQ here
        st = self.e.csr_read(C.STATUS)
        if st & C.STATUS_ERROR:
            raise RuntimeError("LUTX reported ERROR")
        self.e.csr_write(C.IRQ_STAT, C.IRQ_DONE)       # ack
        return self.e.csr_read(C.CYCLES), self.e.csr_read(C.STALLS)

    def infer(self, desc_addr, in_addr, out_addr, batch, active_bank=0):
        e = self.e
        e.csr_write(C.MODEL_DESC, desc_addr)
        e.csr_write(C.IN_ADDR, in_addr)
        e.csr_write(C.OUT_ADDR, out_addr)
        e.csr_write(C.BATCH, batch)
        e.csr_write(C.ACTIVE_BANK, active_bank)
        e.csr_write(C.CTRL, C.ctrl_word(C.MODE_INFER))
        return self._wait()

    def train_micro_batch(self, desc_addr, in_addr, out_addr, batch, lr_q, mom_q):
        e = self.e
        e.csr_write(C.MODEL_DESC, desc_addr)
        e.csr_write(C.IN_ADDR, in_addr)
        e.csr_write(C.OUT_ADDR, out_addr)
        e.csr_write(C.BATCH, batch)
        e.csr_write(C.LR, lr_q)
        e.csr_write(C.MOMENTUM, mom_q)
        e.csr_write(C.CTRL, C.ctrl_word(C.MODE_FWD))   # FWD drives a full step here
        return self._wait()
