"""LUTX memory-mapped register map — the single source of truth.

Used by the functional emulator (sim/emu), the Renode peripheral
(sim/renode/lutx_peripheral.py) and, via `emit_c_header`, the kernel driver's
C header.  Offsets and fields are exactly the proposal's register table.
"""

from __future__ import annotations

# ---- register offsets (byte) ----
CTRL        = 0x00   # start, abort, mode
STATUS      = 0x04   # busy, done, error, current layer
IRQ_EN      = 0x08   # interrupt enables
IRQ_STAT    = 0x0C   # interrupt status, write 1 to clear
MODEL_DESC  = 0x10   # DRAM address of the model descriptor
IN_ADDR     = 0x14   # DRAM address of the input batch
OUT_ADDR    = 0x18   # DRAM address of outputs / class scores
BATCH       = 0x1C   # micro-batch size
LAYER_RANGE = 0x20   # [31:16]=last layer, [15:0]=first layer (chunk granularity)
LR          = 0x24   # learning rate, Q4.12
MOMENTUM    = 0x28   # momentum coefficient, Q4.12
ACTIVE_BANK = 0x2C   # overlay bank select (atomic flip): 0=A, 1=B
VERSION     = 0x30   # version tag of the active bank
CTX_ADDR    = 0x34   # DRAM address for context save / restore
CTX_CMD     = 0x38   # 1=save, 2=restore
CYCLES      = 0x3C   # busy-cycle performance counter
STALLS      = 0x40   # stall cycles (DMA / BRAM-bank conflicts)

REG_SIZE    = 0x44   # size of the CSR window

# ---- CTRL fields ----
CTRL_START  = 1 << 0
CTRL_ABORT  = 1 << 1
CTRL_MODE_SHIFT = 4
CTRL_MODE_MASK  = 0x3 << CTRL_MODE_SHIFT

# modes
MODE_INFER    = 0    # binary truth-table inference (reads active overlay bank)
MODE_FWD      = 1    # relaxed fixed-point forward (reads params, stores acts)
MODE_BACKWARD = 2    # backward: input + parameter gradients
MODE_UPDATE   = 3    # SGD+momentum parameter update

def ctrl_word(mode, start=True, abort=False):
    w = (mode << CTRL_MODE_SHIFT) & CTRL_MODE_MASK
    if start:
        w |= CTRL_START
    if abort:
        w |= CTRL_ABORT
    return w

# ---- STATUS fields ----
STATUS_BUSY  = 1 << 0
STATUS_DONE  = 1 << 1
STATUS_ERROR = 1 << 2
STATUS_LAYER_SHIFT = 8
STATUS_LAYER_MASK  = 0xFF << STATUS_LAYER_SHIFT

# ---- IRQ bits (shared by IRQ_EN / IRQ_STAT) ----
IRQ_DONE  = 1 << 0
IRQ_ERROR = 1 << 1
IRQ_CHUNK = 1 << 2   # chunk-boundary (preemption point)

# ---- CTX_CMD ----
CTX_SAVE    = 1
CTX_RESTORE = 2

_REGS = [("CTRL", CTRL), ("STATUS", STATUS), ("IRQ_EN", IRQ_EN),
         ("IRQ_STAT", IRQ_STAT), ("MODEL_DESC", MODEL_DESC), ("IN_ADDR", IN_ADDR),
         ("OUT_ADDR", OUT_ADDR), ("BATCH", BATCH), ("LAYER_RANGE", LAYER_RANGE),
         ("LR", LR), ("MOMENTUM", MOMENTUM), ("ACTIVE_BANK", ACTIVE_BANK),
         ("VERSION", VERSION), ("CTX_ADDR", CTX_ADDR), ("CTX_CMD", CTX_CMD),
         ("CYCLES", CYCLES), ("STALLS", STALLS)]


def emit_c_header(base_macro="LUTX_BASE") -> str:
    lines = ["/* Auto-generated from hw/lutx/csr_map.py — do not edit. */",
             "#ifndef LUTX_CSR_H", "#define LUTX_CSR_H", "",
             f"#ifndef {base_macro}", f"#define {base_macro} 0xf0000000UL", "#endif",
             f"#define LUTX_REG(o) (*(volatile unsigned int *)({base_macro} + (o)))", ""]
    for name, off in _REGS:
        lines.append(f"#define LUTX_{name:<12} 0x{off:02x}")
    lines += ["",
              f"#define LUTX_CTRL_START  0x{CTRL_START:x}",
              f"#define LUTX_CTRL_ABORT  0x{CTRL_ABORT:x}",
              f"#define LUTX_CTRL_MODE_SHIFT {CTRL_MODE_SHIFT}",
              f"#define LUTX_MODE_INFER    {MODE_INFER}",
              f"#define LUTX_MODE_FWD      {MODE_FWD}",
              f"#define LUTX_MODE_BACKWARD {MODE_BACKWARD}",
              f"#define LUTX_MODE_UPDATE   {MODE_UPDATE}",
              f"#define LUTX_STATUS_BUSY  0x{STATUS_BUSY:x}",
              f"#define LUTX_STATUS_DONE  0x{STATUS_DONE:x}",
              f"#define LUTX_STATUS_ERROR 0x{STATUS_ERROR:x}",
              f"#define LUTX_IRQ_DONE  0x{IRQ_DONE:x}",
              f"#define LUTX_IRQ_ERROR 0x{IRQ_ERROR:x}",
              f"#define LUTX_IRQ_CHUNK 0x{IRQ_CHUNK:x}",
              "", "#endif /* LUTX_CSR_H */", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(emit_c_header())
