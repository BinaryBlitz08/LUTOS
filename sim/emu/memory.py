"""A flat byte-addressable DRAM model for the functional emulator.

Presents the same tiny read/write surface the Renode peripheral sees, so the
LutxEngine code is identical whether it runs here or inside Renode.
"""

from __future__ import annotations

import numpy as np


class SocMemory:
    def __init__(self, size, base=0x40000000):
        self.base = base
        self.buf = bytearray(size)

    def _off(self, addr):
        o = addr - self.base
        if o < 0 or o >= len(self.buf):
            raise IndexError(f"addr 0x{addr:08x} out of DRAM range")
        return o

    # ---- scalar ----
    def read_u32(self, addr):
        o = self._off(addr)
        return int.from_bytes(self.buf[o:o + 4], "little")

    def write_u32(self, addr, val):
        o = self._off(addr)
        self.buf[o:o + 4] = int(val & 0xFFFFFFFF).to_bytes(4, "little")

    # ---- blocks ----
    def read_bytes(self, addr, n):
        o = self._off(addr)
        return bytes(self.buf[o:o + n])

    def write_bytes(self, addr, data):
        o = self._off(addr)
        self.buf[o:o + len(data)] = data

    # ---- typed arrays ----
    def read_i16(self, addr, count):
        return np.frombuffer(self.read_bytes(addr, count * 2), dtype="<i2").astype(np.int64)

    def write_i16(self, addr, arr):
        self.write_bytes(addr, np.asarray(arr, dtype="<i2").tobytes())

    def read_i32(self, addr, count):
        return np.frombuffer(self.read_bytes(addr, count * 4), dtype="<i4").astype(np.int64)

    def write_i32(self, addr, arr):
        self.write_bytes(addr, np.asarray(arr, dtype="<i4").tobytes())

    def read_u8(self, addr, count):
        return np.frombuffer(self.read_bytes(addr, count), dtype=np.uint8).copy()

    def write_u8(self, addr, arr):
        self.write_bytes(addr, np.asarray(arr, dtype=np.uint8).tobytes())
