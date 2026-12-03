# LUTOS — evaluation & synthesis

Consolidated results. Everything runs in simulation (no board);
accuracy from full training is on the bit-exact fixed-point model verified
against the RTL, latency/cycles from the engines + cycle model, utilization from
Yosys `synth_xilinx` for the Digilent Arty A7-100T (XC7A100T: ~63.4k LUT6,
240 DSP48E1, 4.86 Mb BRAM). Fmax/power need Vivado and are flagged as estimates.

## Headline metrics

| metric | result |
|--------|--------|
| MNIST test accuracy (discretized) | **93.8%** (relaxed **95.1%** with thermometer input) |
| discretization drop (relaxed → binary) | ~1.1 pp |
| **minimum inference latency** | **4 cycles (~40 ns @100 MHz)**, hardwired pipeline |
| inference throughput (hardwired) | ~1 image/cycle → **100 M img/s** |
| inference speedup vs software | **~12000×** (hardwired) / ~375× (overlay P=64) |
| inference cost | **1 LUT6 / neuron, 0 DSP** (synthesized) |
| model hot-swap vs partial reconfig | ~32× faster (2.4 KB truth tables vs 90 KB bitstream) |
| on-chip training | real fixed-point datapath, bit-exact vs golden |

## Accuracy (E1/E2)

| config | relaxed test | discrete test | drop |
|--------|-------------:|--------------:|-----:|
| full + thermometer (1568→4×2000), 40 ep | **95.06%** | **93.81%** | 1.25 pp |
| full (784→4×2000), Adam, 40 ep | 94.86% | 93.81% | 1.05 pp |
| scaled (196→512,512,500), Adam | 82.0% | 80.6% | 1.4 pp |
| scaled, L1 fixed-point SGD+mom | 78.7% | 77.0% | 1.7 pp |

Thermometer input coding (2 thresholds → 1568 bits, `eval/train_thermometer.py`)
lifts relaxed accuracy past 95%; the discretized network holds at 93.8%.
Per-config accuracy detail: `ACCURACY.md`.

The bilinear 4-parameter neuron trains and discretizes with a small drop;
fixed-point (nearest rounding) trails the float ceiling by a few points. Golden
gradients match PyTorch autograd at cosine 0.9999–1.0000.

## Inference latency & throughput (E3) — minimum inference time

Binary LUT inference is pure logic (synth: 1 LUT6/neuron, 0 DSP), so parallelism
is cheap and inference is extremely fast:

| config | software (C) | LUTX P=16 | LUTX P=64 | hardwired |
|--------|-------------:|----------:|----------:|----------:|
| scaled | 9144 cyc / 91 µs | 96 / 0.96 µs | 24 / 0.24 µs | **3 cyc / 30 ns** |
| full   | 48000 cyc / 480 µs | 500 / 5 µs | 128 / 1.28 µs | **4 cyc / 40 ns** |

Minimum inference latency = the hardwired pipeline, L cycles (one per layer):
**~40 ns and ~100 M img/s** for the full 4-layer model — ~12000× faster than a
software bit-sliced baseline. (`eval/infer_latency.py`.)

## Synthesis / utilization (E10), XC7A100T

Per processing element (Yosys synth_xilinx, flattened):

| block | LUT | DSP48E1 | CARRY4 | role |
|-------|----:|--------:|-------:|------|
| binary inference PE | 1 | 0 | 0 | serving (nearly free) |
| forward PE + sigmoid ROMs | ~2242 | 10 | 81 | relaxed forward (training) |
| backward PE | ~2494 | 60 | 280 | gradients (training) |
| SGD+momentum update | ~232 | 4 | 49 | optimizer |

Implications: inference scales to full parallelism for a few thousand LUTs and
0 DSP. Training is DSP-bound — the backward PE's 60 DSPs cap a shared PE array at
P≈4 within the 240-DSP budget (the P=4/8 design point). BRAM for the full config's
training state (~3.3 Mb: params+momentum+gradients+activations+overlay) fits the
4.86 Mb device. The binary-inference overlay + class head add negligible logic.

## Training on chip (real datapath)

`lutx_train_top` performs a real fixed-point training step (backward + SGD/
momentum), bit-exact vs golden, and runs on the SoC under kernel control
(weights/momentum evolve — see `kernel/README.md`). Training *compute* is now
hardware, not modeled.

## Scheduling & memory policies

- **E5 preemption granularity**: inference p-max latency 180460 → 20375 cyc
  (~9×) from FIFO to layer-boundary preemption, elapsed ~constant.
- **E6 context switch**: partitioned 202 cyc vs shared+spill 13894 cyc (~68×).
- **E7 learning-aware vs fixed**: 6 versions deployed during training vs 1 — same
  latency, accuracy served sooner.
- **E9 paging**: hit rate 0% / 41% / 75% for S = 1 / 2 / 3 overlay slots; overlay
  swap ~32× faster than partial bitstream.

(Full tables: `SCHEDULING.md`.)

## Energy (estimate)

Energy/inference = dynamic power × cycles. Binary inference uses no multipliers
(0 DSP) and a handful of LUTs/cycle, so per-inference energy is dominated by the
few-cycle logic path — orders of magnitude below a multiply-accumulate design.
Absolute power needs a Vivado report (not installed); the cycle counts above are
the exact multiplier.

## Verification levels

L0 PyTorch float · L1 bit-exact fixed-point golden (full MNIST training) · L2
functional emulator + kernel · L3 cocotb/Verilator RTL (11 tests bit-exact vs
golden) · L4 Yosys synthesis. Every number names the level it was measured at.

## Honest scope

All results are from simulation and synthesis. No physical FPGA; Fmax, power, and
real DRAM/I/O timing are future work. Fmax is assumed 100 MHz for time figures;
the software inference baseline is an instruction-count estimate; the partial-
bitstream size in the paging comparison is an estimate pending Vivado.
