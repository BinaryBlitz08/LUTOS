"""Binary model descriptor laid out in DRAM.

model_create writes this; LUTX reads MODEL_DESC to find the topology and the
DRAM addresses of each layer's parameters, overlay banks, activations and
gradients.  Wiring is stored only as its seed (engine regenerates it, exactly
as the RTL will), keeping the descriptor compact.

Layout (little-endian u32 words):
  header: magic, version, num_inputs, num_layers, num_classes, group_size,
          tau_q (Q4.12), wiring_seed, active_bank, flags
  then num_layers records of:
          width, params_addr, bankA_addr, bankB_addr, act_addr, grad_addr
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from model.config import NetConfig
from model.golden.fixedpt import to_q, from_q, PARAM_F

MAGIC = 0x5855544C   # 'LUTX'
HDR_WORDS = 10
REC_WORDS = 6


@dataclass
class LayerLayout:
    width: int
    params_addr: int
    bankA_addr: int
    bankB_addr: int
    act_addr: int
    grad_addr: int


@dataclass
class ModelLayout:
    cfg: NetConfig
    version: int
    active_bank: int
    layers: list[LayerLayout]

    def pack(self) -> bytes:
        c = self.cfg
        hdr = struct.pack("<10I", MAGIC, self.version, c.num_inputs,
                          len(c.layers), c.num_classes, c.group_size,
                          int(to_q(c.temperature, PARAM_F)), c.wiring_seed,
                          self.active_bank, 0)
        recs = b"".join(struct.pack("<6I", L.width, L.params_addr, L.bankA_addr,
                                    L.bankB_addr, L.act_addr, L.grad_addr)
                        for L in self.layers)
        return hdr + recs


def read_layout(mem, addr) -> ModelLayout:
    hdr = mem.read_bytes(addr, HDR_WORDS * 4)
    (magic, version, num_inputs, num_layers, num_classes, group_size,
     tau_q, seed, active_bank, _flags) = struct.unpack("<10I", hdr)
    if magic != MAGIC:
        raise ValueError(f"bad descriptor magic 0x{magic:08x} at 0x{addr:08x}")
    layers = []
    off = addr + HDR_WORDS * 4
    widths = []
    for i in range(num_layers):
        rec = mem.read_bytes(off + i * REC_WORDS * 4, REC_WORDS * 4)
        w, pa, ba, bb, aa, ga = struct.unpack("<6I", rec)
        widths.append(w)
        layers.append(LayerLayout(w, pa, ba, bb, aa, ga))
    cfg = NetConfig(name="dram", num_inputs=num_inputs, layers=tuple(widths),
                    num_classes=num_classes, temperature=from_q(tau_q, PARAM_F),
                    wiring_seed=seed)
    return ModelLayout(cfg=cfg, version=version, active_bank=active_bank,
                       layers=layers)
