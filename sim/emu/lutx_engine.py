"""LutxEngine — functional model of the LUTX accelerator behind its CSRs (L2).

The engine sees only (a) 32-bit CSR reads/writes and (b) a byte-addressable
memory object, so the identical code runs in the pure-Python emulator and as a
Renode peripheral.  The arithmetic is the Phase-1 golden model, so L2 results
are bit-identical to L1 and (by Phase-3 verification) to the RTL.

DRAM conventions set up by the kernel (model_create / train_submit):
  * params region per layer : [w: N*4 int16 Q4.12][momentum: N*4 int16 Q4.12]
  * overlay bank per layer   : N*4 packed bits (LSB-first), truth tables
  * inference IN_ADDR  : BATCH rows of ceil(num_inputs/8) packed input bytes
  * inference OUT_ADDR : BATCH predicted labels (u32 each)
  * training  IN_ADDR  : packed input rows, then BATCH label bytes
  * training  OUT_ADDR : [0]=loss as float32 bits
"""

from __future__ import annotations

import numpy as np

from model.config import NetConfig
from model.golden.golden_net import GoldenLUTNet
from model.golden.fixedpt import from_q, PARAM_F
from hw.lutx import csr_map as C
from .descriptor import read_layout

P_DEFAULT = 8   # processing elements (cycle model; exact timing comes from L3)


def _unpack_bits(mem, addr, count):
    nbytes = (count + 7) // 8
    raw = mem.read_u8(addr, nbytes)
    return np.unpackbits(raw, bitorder="little")[:count]


class LutxEngine:
    def __init__(self, mem, P=P_DEFAULT):
        self.mem = mem
        self.P = P
        self.reg = {C.CTRL: 0, C.STATUS: 0, C.IRQ_EN: 0, C.IRQ_STAT: 0,
                    C.MODEL_DESC: 0, C.IN_ADDR: 0, C.OUT_ADDR: 0, C.BATCH: 0,
                    C.LAYER_RANGE: 0, C.LR: 0, C.MOMENTUM: 0, C.ACTIVE_BANK: 0,
                    C.VERSION: 0, C.CTX_ADDR: 0, C.CTX_CMD: 0, C.CYCLES: 0,
                    C.STALLS: 0}
        self.irq_line = False

    # ------------------------------------------------------------- CSR I/O --
    def csr_read(self, off):
        return self.reg.get(off, 0) & 0xFFFFFFFF

    def csr_write(self, off, val):
        val &= 0xFFFFFFFF
        if off == C.IRQ_STAT:                 # write-1-to-clear
            self.reg[C.IRQ_STAT] &= ~val
            self._update_irq()
            return
        self.reg[off] = val
        if off == C.CTRL and (val & C.CTRL_START):
            self._run((val & C.CTRL_MODE_MASK) >> C.CTRL_MODE_SHIFT)

    def _update_irq(self):
        self.irq_line = bool(self.reg[C.IRQ_STAT] & self.reg[C.IRQ_EN])

    def _finish(self, cycles, stalls=0, error=False):
        self.reg[C.CYCLES] = cycles & 0xFFFFFFFF
        self.reg[C.STALLS] = stalls & 0xFFFFFFFF
        st = C.STATUS_DONE | (C.STATUS_ERROR if error else 0)
        self.reg[C.STATUS] = st
        self.reg[C.IRQ_STAT] |= C.IRQ_DONE | (C.IRQ_ERROR if error else 0)
        self._update_irq()

    # ------------------------------------------------------- model loading --
    def _load_net(self, layout):
        net = GoldenLUTNet(layout.cfg, seed=0)
        for li, L in enumerate(layout.layers):
            n = L.width
            w = self.mem.read_i16(L.params_addr, n * 4).reshape(n, 4)   # Q4.12
            m = self.mem.read_i32(L.params_addr + n * 8, n * 4).reshape(n, 4)  # wide
            net.w[li] = w
            net.m[li] = m
        return net

    def _store_params(self, layout, net):
        for li, L in enumerate(layout.layers):
            n = L.width
            self.mem.write_i16(L.params_addr, net.w[li].reshape(-1))
            self.mem.write_i32(L.params_addr + n * 8, net.m[li].reshape(-1))

    def _load_tables(self, layout, bank):
        tts = []
        for L in layout.layers:
            addr = L.bankA_addr if bank == 0 else L.bankB_addr
            bits = _unpack_bits(self.mem, addr, L.width * 4)
            tts.append(bits.reshape(L.width, 4).astype(np.uint8))
        return tts

    # ------------------------------------------------------------ execution -
    def _run(self, mode):
        self.reg[C.STATUS] = C.STATUS_BUSY
        layout = read_layout(self.mem, self.reg[C.MODEL_DESC])
        cfg = layout.cfg
        B = self.reg[C.BATCH]
        in_bytes = (cfg.num_inputs + 7) // 8
        try:
            if mode == C.MODE_INFER:
                self._run_infer(layout, cfg, B, in_bytes)
            else:
                self._run_train(layout, cfg, B, in_bytes)
        except Exception as e:  # noqa: BLE001 - surface as hardware error
            self._finish(0, error=True)
            raise

    def _run_infer(self, layout, cfg, B, in_bytes):
        bank = self.reg[C.ACTIVE_BANK]
        tts = self._load_tables(layout, bank)
        # gather packed input rows
        x = np.empty((B, cfg.num_inputs), dtype=np.uint8)
        for i in range(B):
            x[i] = _unpack_bits(self.mem, self.reg[C.IN_ADDR] + i * in_bytes,
                                cfg.num_inputs)
        bits = x
        for (idx_a, idx_b), tt in zip(_wiring(cfg), tts):
            a = bits[:, idx_a].astype(np.int64)
            b = bits[:, idx_b].astype(np.int64)
            sel = (a << 1) | b
            bits = np.take_along_axis(tt[None, :, :], sel[:, :, None], axis=2)[:, :, 0]
        grp = bits.reshape(B, cfg.num_classes, cfg.group_size).sum(axis=2)
        pred = grp.argmax(axis=1).astype(np.uint32)
        for i in range(B):
            self.mem.write_u32(self.reg[C.OUT_ADDR] + i * 4, int(pred[i]))
        # cycle model: ~ceil(N/P) neuron-cycles per sample
        per = sum((w + self.P - 1) // self.P for w in cfg.layers)
        self._finish(cycles=B * per)

    def _run_train(self, layout, cfg, B, in_bytes):
        net = self._load_net(layout)
        x = np.empty((B, cfg.num_inputs), dtype=np.uint8)
        for i in range(B):
            x[i] = _unpack_bits(self.mem, self.reg[C.IN_ADDR] + i * in_bytes,
                                cfg.num_inputs)
        labels = self.mem.read_u8(self.reg[C.IN_ADDR] + B * in_bytes, B).astype(np.int64)
        lr = from_q(self.reg[C.LR], PARAM_F)
        mom = from_q(self.reg[C.MOMENTUM], PARAM_F)
        loss, info = net.train_step(x, labels, lr=lr, momentum=mom)
        self._store_params(layout, net)
        self.mem.write_bytes(self.reg[C.OUT_ADDR],
                             np.float32(loss).tobytes())
        # cycle model: forward+backward+update ~ 3 passes of ceil(N/P) per sample
        per = sum((w + self.P - 1) // self.P for w in cfg.layers)
        self._finish(cycles=3 * B * per, stalls=info["stalls"])


# wiring cache so infer/train reuse the same regenerated arrays
_WCACHE = {}


def _wiring(cfg: NetConfig):
    key = (cfg.num_inputs, cfg.layers, cfg.wiring_seed)
    if key not in _WCACHE:
        from model.wiring import build_wiring
        _WCACHE[key] = build_wiring(cfg)
    return _WCACHE[key]
