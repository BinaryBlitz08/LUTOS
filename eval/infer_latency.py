"""Phase 6 inference-latency analysis: LUTX binary inference vs software, and
the minimum achievable latency.

Grounding (from Yosys synth_xilinx, XC7A100T):
  * binary-inference PE (lutx_pe_infer) = 1 LUT6, 0 DSP  -> inference is logic
  * forward PE ~2.2k LUT + 10 DSP, backward PE ~2.5k LUT + 60 DSP (training)
So inference costs ~1 LUT/neuron and no DSP: a parallel/hardwired inference runs
at logic speed; the overlay engine does ceil(width/P) cycles/layer with P PEs.
"""

from __future__ import annotations

FMAX_MHZ = 100.0          # target clock (Yosys has no timing; Vivado would refine)
CONFIGS = {
    "scaled (196->512,512,500)": [512, 512, 500],
    "full (784->4x2000)":        [2000, 2000, 2000, 2000],
}
# software bit-sliced LUT inference on the VexRiscv: ~k instructions per neuron
# amortised (gather 2 inputs, 4-entry table lookup, pack), ~1 IPC.
SW_CYC_PER_NEURON = 6


def latency_cycles(widths, P):
    # overlay binary inference: ceil(width/P) cycles per layer, 1 image
    return sum((w + P - 1) // P for w in widths)


def report():
    print(f"{'config':<28}{'path':<22}{'cyc/img':>9}{'us@100MHz':>11}{'img/s':>13}")
    for name, widths in CONFIGS.items():
        N = sum(widths)
        L = len(widths)
        sw = N * SW_CYC_PER_NEURON
        rows = [
            ("software (bit-sliced C)", sw),
            ("LUTX overlay P=8",  latency_cycles(widths, 8)),
            ("LUTX overlay P=16", latency_cycles(widths, 16)),
            ("LUTX overlay P=64", latency_cycles(widths, 64)),
            ("hardwired (pipelined)", L),     # ~1 cycle/layer, min latency
        ]
        for i, (path, cyc) in enumerate(rows):
            us = cyc / FMAX_MHZ
            ips = FMAX_MHZ * 1e6 / cyc
            tag = name if i == 0 else ""
            print(f"{tag:<28}{path:<22}{cyc:>9}{us:>11.2f}{ips:>13.0f}")
        # speedups vs software
        best = latency_cycles(widths, 64)
        hw = L
        print(f"{'':<28}{'-> LUTX P=64 speedup':<22}{sw/best:>8.0f}x")
        print(f"{'':<28}{'-> hardwired speedup':<22}{sw/hw:>8.0f}x (latency lower bound)")
        print()
    print("Inference uses 0 DSP and ~1 LUT/neuron (synth), so high P / full")
    print("parallelism is cheap -> minimum inference latency is the hardwired")
    print(f"pipeline: L cycles (~{len(CONFIGS['full (784->4x2000)'])*10:.0f} ns for 4 layers "
          f"@100MHz), throughput ~1 image/cycle (100 Mimg/s).")


if __name__ == "__main__":
    report()
