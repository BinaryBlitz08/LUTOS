"""256-entry piecewise-linear sigmoid ROM: parameter w (Q4.12) -> prob q (Q0.16).

The LUTX hardware has no exponential unit; it converts parameters to corner
probabilities through this table.  The domain is the full Q4.12 signed range
[-8, +8).  Entry k holds sigmoid at w = (k*256 - 32768)/4096 in Q0.16; a lookup
takes the top 8 bits of (w_raw + 32768) as the entry index and the low 8 bits
as a Q0.8 fraction for linear interpolation to the next entry.
"""

from __future__ import annotations

import numpy as np

N_ENTRIES = 256
_STEP = 1 << 8   # w_raw units per entry (0.0625 in Q4.12)


def _build_table():
    # 257 breakpoints so the last entry can interpolate to its right edge.
    ks = np.arange(N_ENTRIES + 1, dtype=np.float64)
    w = (ks * _STEP - 32768) / (1 << 12)           # float w at each breakpoint
    q = 1.0 / (1.0 + np.exp(-w))                    # sigmoid in [0,1]
    return np.clip(np.round(q * (1 << 16)), 0, 65535).astype(np.int64)


_TABLE = _build_table()   # shape (257,), Q0.16


def sigmoid_q(w_raw):
    """w_raw: signed Q4.12 int array -> q raw Q0.16 int array (PWL, fixed-point)."""
    w_raw = np.clip(np.asarray(w_raw, dtype=np.int64), -32768, 32767)
    pos = w_raw + 32768                 # [0, 65535]
    idx = pos >> 8                       # entry 0..255
    frac = pos & 0xFF                    # Q0.8 fraction
    base = _TABLE[idx]
    nxt = _TABLE[idx + 1]
    # base + (nxt-base)*frac/256, round to nearest
    return base + (((nxt - base) * frac + 128) >> 8)


def sigmoid_table():
    return _TABLE.copy()


if __name__ == "__main__":
    from .fixedpt import to_q, from_q
    # accuracy of the PWL ROM vs true sigmoid over the parameter range
    w = np.linspace(-8, 7.99, 4000)
    approx = from_q(sigmoid_q(to_q(w, 12)), 16)
    exact = 1 / (1 + np.exp(-w))
    err = np.abs(approx - exact)
    print(f"sigmoid ROM: max abs err={err.max():.3e}  mean={err.mean():.3e}")
