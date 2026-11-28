# LUTOS

**A learning-aware operating system for on-FPGA LUT-network training and inference.**

LUTOS runs on a RISC-V soft-core FPGA SoC and treats neural models as first-class,
versioned, preemptible kernel objects — created, trained, checkpointed, paged, and
served under OS control. The models are *LUT networks*: each neuron is a soft
2-input lookup table whose trained parameters discretize directly into a 4-bit
truth table. A model swap is therefore a DMA of truth tables into a logic overlay —
reconfiguration at **memory speed**, not bitstream speed — and inference is pure
Boolean logic: **1 LUT6, 0 DSP per neuron**.

The result is a machine where a model can be trained on-chip, versioned, and hot-swapped
into service in microseconds, while the kernel preempts training to keep inference latency low.

## What it does

- **Inference at ~40 ns.** A hardwired 4-layer model classifies MNIST in 4 clock
  cycles (~40 ns @100 MHz, ~100 M img/s) — about **12000×** a software bit-sliced
  baseline. The shared overlay engine serves any paged-in model at ~1.3 µs.
- **Trains on-chip.** A real fixed-point datapath (backward pass + SGD with momentum,
  Q0.16 activations / Q4.12 params, stochastic rounding) runs on the SoC under kernel
  control — weights and momentum evolve in hardware, not in a model.
- **Models are kernel objects.** Create, train, commit a version, serve, checkpoint,
  and page — all through syscalls. The accelerator scheduler preempts training for
  inference and auto-commits improved versions as training progresses.
- **Isolated and observable.** PMP enforces memory isolation on a secure VexRiscv core;
  UART telemetry reports real cycle counts.

## Headline results

| Metric | Value |
|--------|-------|
| MNIST test accuracy (discretized) | **93.8%** (relaxed **95.1%** with thermometer input), ~1 pp drop |
| Minimum inference latency | **~40 ns** (hardwired 4-layer pipeline @100 MHz), ~100 M img/s |
| Inference vs software | **~12000×** (hardwired) / ~375× (overlay engine) |
| Inference cost | **1 LUT6, 0 DSP per neuron** (synthesized) |
| Model hot-swap vs partial reconfig | **~32×** faster (2.4 KB truth tables vs ~90 KB bitstream) |
| On-chip training | real fixed-point datapath, bit-exact vs golden model |

Full evaluation and synthesis numbers: [`eval/results/EVALUATION.md`](eval/results/EVALUATION.md).

## How it fits together

LUTOS is a vertical stack, each layer verified against the one below it.

**The model.** Each neuron is a bilinear 4-parameter soft LUT: four corner weights
pass through a sigmoid to corner probabilities, and the relaxed output is a nested
interpolation over the two inputs. Discretizing (truth value = 1 iff weight ≥ 0) turns
the trained neuron into a 4-bit truth table. Sparse 2-input wiring between layers is
fixed from a seed. A float PyTorch model (`model/reference/`) establishes the accuracy
ceiling; a bit-exact fixed-point model (`model/golden/`) is the arithmetic contract the
hardware must reproduce — its hand-derived gradients match PyTorch autograd at cosine
0.9999–1.0000.

**The accelerator (LUTX).** Synthesizable Verilog (`hw/lutx/rtl/`) implements the
datapath as processing elements — sigmoid ROM, relaxed forward, backward (input and
parameter gradients), SGD+momentum update, and binary inference — each matched
**bit-exact against the golden model** over thousands of random inputs. Layer engines
stream many neurons through a shared PE with BRAM banks, a sequencer, and a scatter-add
gradient path. Two DMA/CSR tops wrap it: `lutx_infer_top` parses a model descriptor from
DRAM, DMAs each layer's connectivity and truth tables into the engine, sweeps the layers,
and writes back a prediction; `lutx_train_top` runs a real backward + SGD training step.

**The SoC.** LUTX is wrapped as LiteX peripherals on a VexRiscv SoC (`hw/soc/`). The
whole system boots and runs **end-to-end in `litex_sim`** (Verilator): the CPU drives
LUTX over its CSRs and Wishbone DMA to a correct prediction, and the training peripheral
updates weights in place.

**The kernel (LUTOS).** A small kernel (`kernel/`) boots on the secure VexRiscv core and
makes models into managed objects:

- **Model manager** — lifecycle, versioning, and a DRAM-resident descriptor per model.
- **Syscalls** — a custom trap vector and `ecall` dispatch for model create / commit /
  serve.
- **Scheduler** — a cooperative round-robin process scheduler, plus an **accelerator
  scheduler** that preempts training at layer boundaries for low-latency inference and
  auto-commits improved versions (learning-aware policy).
- **Model paging** — overlay slots with LRU eviction, so more models than fit in logic
  can be served, swapping at truth-table (not bitstream) cost.
- **Isolation & telemetry** — PMP-enforced memory isolation and real-cycle UART tracing.

## Verification

Every number is tagged with the level it was measured at:

- **L0** — PyTorch float reference.
- **L1** — NumPy bit-exact fixed-point golden model (full MNIST training).
- **L2** — functional CSR-level emulator and the kernel running against it.
- **L3** — cocotb/Verilator RTL tests (11 tests, bit-exact vs golden).
- **L4** — Yosys `synth_xilinx` synthesis for the Digilent Arty A7-100T (XC7A100T).

Results are from simulation and synthesis. Physical-FPGA bring-up — Fmax, power, and
real DRAM/I/O timing — needs Vivado and a board, and is the natural next step; time
figures assume 100 MHz and the software inference baseline is an instruction-count
estimate.

## Layout

```
model/
  config.py        network configs (scaled, full) + wiring/data helpers
  wiring.py        fixed random sparse 2-in wiring from a seed
  data.py          MNIST -> pooled, binarized / thermometer-coded bit arrays
  reference/       float PyTorch net, training, discretization (L0)
  golden/          bit-exact fixed-point model (L1): fixedpt, sigmoid_rom,
                   golden_net, train
  export/          params -> overlay truth tables + model descriptor + model.bin
hw/
  lutx/csr_map.py  LUTX register map (single source of truth) + C-header emitter
  lutx/rtl/        synthesizable LUTX datapath (sigmoid ROM, fwd, bwd, update,
                   infer, neuron, layer engines, infer/train tops); bit-exact vs golden
  lutx/tests/      cocotb/Verilator bit-exact tests
  soc/             LiteX peripherals + SoC build + litex_sim runner + Verilog export
  tests/           functional-emulation checks (infer, train, hot-swap)
sim/
  emu/             pure-Python functional emulator: DRAM, descriptor, CSR-driven engine
  renode/          Renode bridge: CPython LUTX server + peripheral/platform
kernel/
  kmain.c          demo: pmp probe, model create/commit, serve, scheduling, paging, training
  model/           model objects + paging (overlay slots + LRU)
  accel/ proc/ sys/ arch/ trace/   accel scheduler, round-robin, syscalls, trap+PMP, telemetry
  drivers/         lutx.c / lutx_train.c + generated lutx_csr.h
eval/
  infer_latency.py       latency / throughput / speedup analysis
  train_thermometer.py   thermometer-coded full-config training
  results/               trained params, logs, EVALUATION.md
tests/             golden-vs-float forward & gradient cross-checks
docs/              toolchain setup
```

## Quickstart

```bash
pip install torch torchvision numpy

# float reference
python -m model.reference.train --config scaled --epochs 12 --opt adam --lr 0.01
python -m model.reference.train --config full  --epochs 20 --opt adam --lr 0.01 \
       --save eval/results/full_l0_params.npz

# fixed-point golden model (on-chip training path, from scratch)
python -m model.golden.train --config scaled --epochs 10 --rounding nearest
python -m model.golden.train --config scaled --epochs 10 --rounding stochastic

# cross-check the golden model against autograd
python -m tests.test_golden_vs_float

# export a trained model to overlay truth tables
python -m model.export.export_tables --config full \
       --params eval/results/full_l0_params.npz --out eval/results/export_full

# drive LUTX through its CSRs over a DRAM model (infer, train, hot-swap)
python -m hw.tests.test_emu_engine
python -m sim.renode.lutx_server --selftest

# LUTX RTL, bit-exact vs golden (cocotb + Verilator)
python -m pytest hw/lutx/tests/ -q

# LiteX LUTX core -> Verilog, lint with Verilator (needs ~/lutos-env + verilator)
~/lutos-env/bin/python -m hw.soc.lutos_soc --verilog && verilator --lint-only build/lutx.v

# best-accuracy training with thermometer input coding
python -m eval.train_thermometer --epochs 40
```

> **Optimizers.** The bilinear 4-parameter neuron starts in a flat region (all corner
> probabilities ≈ 0.5). Adam escapes it at lr ≈ 0.01; plain SGD+momentum — what the
> hardware uses — needs a much larger lr ≈ 1.0, and trains fine once tuned.
