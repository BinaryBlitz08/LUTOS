"""Fixed-point primitives for the L1 golden model.

The golden model is the single source of truth for arithmetic: every rounding
mode, saturation and RNG choice specified here is what the LUTX RTL must mirror
bit-for-bit in Phase 3.  Number formats (from the proposal):

    activations a,b,y, probabilities q   unsigned Q0.16   value = raw / 2**16
    parameters w, momentum               signed   Q4.12   value = raw / 2**12
    gradient accumulators                signed   32-bit

All arithmetic is done on NumPy integer arrays with int64 intermediates; the
only shifts that lose bits are the explicit ones here, each with a chosen
rounding mode (nearest or stochastic).
"""

from __future__ import annotations

import numpy as np

ACT_F = 16     # Q0.16 fractional bits (activations, probabilities)
PARAM_F = 12   # Q4.12 fractional bits (parameters, momentum)
ONE_Q016 = 1 << ACT_F          # 65536 == 1.0 in Q0.16

_UINT32 = np.uint64(0xFFFFFFFF)


def to_q(x, frac_bits):
    """Float -> fixed-point raw int (round to nearest)."""
    return np.round(np.asarray(x, dtype=np.float64) * (1 << frac_bits)).astype(np.int64)


def from_q(raw, frac_bits):
    """Fixed-point raw int -> float."""
    return np.asarray(raw, dtype=np.float64) / (1 << frac_bits)


def sat(raw, bits, signed=True):
    """Saturate raw to a `bits`-wide integer."""
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    return np.clip(raw, lo, hi)


# ---------------------------------------------------------------- rounding ---
class Rounder:
    """Rounds right-shifts, 'nearest' (round half up) or 'stochastic'.

    Stochastic rounding draws its dither bits from a counter-based xorshift
    stream (an LFSR-family generator): deterministic and reproducible from a
    seed, so bit-exact comparison with the RTL stays possible once the RTL
    pins the same generator in Phase 3.
    """

    def __init__(self, mode="nearest", seed=0xC0DE):
        assert mode in ("nearest", "stochastic")
        self.mode = mode
        self.seed = np.uint64(seed)
        self._ctr = np.uint64(0)

    def _dither(self, n, shift):
        """n uint values in [0, 2**shift) from the xorshift stream."""
        idx = np.arange(n, dtype=np.uint64)
        s = (self.seed
             ^ (self._ctr * np.uint64(0x9E3779B97F4A7C15))
             ^ (idx * np.uint64(0xBF58476D1CE4E5B9))) & _UINT32
        self._ctr += np.uint64(1)
        # xorshift32 scramble
        s ^= (s << np.uint64(13)) & _UINT32
        s ^= (s >> np.uint64(17))
        s ^= (s << np.uint64(5)) & _UINT32
        s &= _UINT32
        return (s & np.uint64((1 << shift) - 1)).astype(np.int64)

    def rshift(self, val, shift):
        """Right-shift a signed int array by `shift`, with rounding."""
        val = np.asarray(val, dtype=np.int64)
        if shift <= 0:
            return val << (-shift)
        if self.mode == "nearest":
            return (val + (1 << (shift - 1))) >> shift
        # stochastic: add dither in [0,2**shift) then floor-shift
        flat = val.reshape(-1)
        d = self._dither(flat.size, shift).reshape(val.shape)
        return (val + d) >> shift


def fxmul(x, y, shift, rounder):
    """(x*y) >> shift with rounding; x,y int arrays, int64 intermediate."""
    prod = np.asarray(x, dtype=np.int64) * np.asarray(y, dtype=np.int64)
    return rounder.rshift(prod, shift)
