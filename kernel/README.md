# LUTOS kernel (Phase 4)

A bare-metal RISC-V kernel that boots on the VexRiscv in the LUTX SoC and manages
neural models as first-class, versioned kernel objects served through the LUTX
accelerator. This is the Phase-4 **inference-serving milestone** (the proposal's
D1 "deploy and serve"); processes/scheduler/PMP and the training-side manager are
the next increments.

## Layout

```
kernel/
  kmain.c            entry: create + commit a model, serve inference, report
  drivers/lutx.{c,h} LUTX driver: program CSRs, launch, poll, cache-coherent DMA
  model/model.{c,h}  model manager: model objects, lifecycle, DRAM layout, infer
  model/model_data.h generated: a trained LUT model + MNIST test images (C arrays)
  model/gen_model_data.py  regenerates model_data.h from the golden model
  drivers/lutx_csr.h generated bare register map (for non-LiteX targets)
  fw/                firmware build (Makefile + linker.ld) against the SoC build
```

## What it does

`model_create_builtin()` lays the embedded model into a DRAM arena in the exact
descriptor format LUTX expects (header + per-layer {width, conn_addr, tt_addr},
connectivity words, truth tables). `model_commit()` moves it to DEPLOYED and
bumps its version. `model_infer()` writes an image into the input buffer and
calls the LUTX driver, which flushes caches, programs the CSRs
(`model_desc/in_addr/out_addr/start`), polls `done`, invalidates caches, and
returns the predicted class LUTX wrote back to DRAM.

## Status — runs end-to-end in litex_sim ✅

The kernel **boots on the VexRiscv in `litex_sim` and runs the full demo**:

```
LUTOS: learning-aware FPGA OS / kernel booting on VexRiscv
[pmp] configured arena region ...
[model] id=0 DEPLOYED version 1 via syscall
[proc] round-robin: server/logA/logB interleave; server infers via ecall -> LUTX
[accel] mixed workload: 24 training chunks, 6 inference arrivals
[accel] served 6 inferences with chunk-bounded latency
[accel] learning-aware val 50%->~70% -> model version 7 (6 auto-commits)
[trace] 97 events dumped over UART
```

Subsystems (all present and exercised):

| Subsystem | File | What runs |
|-----------|------|-----------|
| boot + HAL | `fw/` + LiteX crt0 | CPU resets into the firmware (integrated main RAM + `--ram-init`) |
| model manager | `model/` | models as kernel objects, lifecycle, DRAM descriptor, `model_infer` |
| LUTX driver | `drivers/lutx.c` | inference: CSR program + poll + cache flush/invalidate for DMA |
| LUTX train driver | `drivers/lutx_train.c` | drives `lutx_train_top` (real on-chip backward+SGD per layer) |
| **ecall syscalls** | `arch/trap.S`, `arch/arch.c`, `sys/` | trap vector → dispatch (`sys_infer`/`sys_model_commit` work) |
| **round-robin scheduler** | `proc/` | cooperative kernel tasks + `proc_switch` context switch |
| **accelerator scheduler** | `accel/` | inference preempts training at chunk boundaries + learning-aware auto-commit |
| **PMP isolation** | `arch/arch.c` | locked deny region; a probe is BLOCKED + recovered (secure core) |
| **model paging** (Phase 5) | `model/model.c` | S overlay slots + LRU eviction, slot-miss DMA, memory-speed swap vs partial-bitstream |
| **telemetry** | `trace/` | timestamped (LiteX timer) event ring buffer dumped over UART |

Caveat status (addressed):
- ✅ **Real cycle counts** — telemetry and latencies use the LiteX `timer0`
  peripheral (the VexRiscv cycle CSR reads 0 in sim), so numbers are real
  (e.g. inference p-max latency ~14k cyc).
- ✅ **PMP enforced** — built with `--cpu-variant secure` (PMP-enabled VexRiscv).
  `pmp_setup()` installs a locked, no-permission region; a probe of it is
  **BLOCKED** and recovered by the trap handler (real isolation).
- ✅ **Real on-chip training on the SoC** — `lutx_train_top` is verified
  bit-exact vs golden (`test_train_top`), wired in as a second LUTX peripheral
  (`hw/soc/lutx_train_core.py`, CSR base `lutxt`), and driven by the kernel
  (`drivers/lutx_train.c`). `kmain`'s `train_demo()` runs real HW backward+SGD
  steps on a layer and watches the weights/momentum evolve — training compute is
  now a real datapath under kernel control, not modeled. (The accelerator
  scheduler's mixed-workload demo still uses the modeled val curve for the
  learning-aware policy study; its train chunks can now call `lutx_train_layer`.)

## Build + run

```bash
# 1. build the SoC with integrated main RAM (generates build/sim headers)
CXXFLAGS=-std=c++17 PATH=~/lutos-env/bin:$PATH PYTHONPATH=~/litex/litex \
  ~/lutos-env/bin/python -m hw.soc.run_litex_sim --integrated-main-ram-size 0x1000000 \
  --threads 4            # ctrl-C once it boots; headers are now in build/sim

# 2. build the kernel firmware against that SoC build
make -C kernel/fw BUILD_DIR=$PWD/build/sim          # -> kernel/fw/lutos.bin

# 3. boot it: firmware baked into main RAM + auto-booted (no serialboot needed)
CXXFLAGS=-std=c++17 PATH=~/lutos-env/bin:$PATH PYTHONPATH=~/litex/litex \
  ~/lutos-env/bin/python -m hw.soc.run_litex_sim --integrated-main-ram-size 0x1000000 \
  --ram-init kernel/fw/lutos.bin --threads 4
```

`model_data.h` is regenerated with `python -m kernel.model.gen_model_data`.

## Real on-chip training on the SoC (lutx_train_top)

`train_demo()` runs real HW backward+SGD steps on a layer via the `lutxt`
peripheral and the `lutx_train_layer` driver — weights and momentum evolve under
kernel control (fixed upstream gradient, so it shows the SGD+momentum dynamics):

```
[train] real on-chip training steps (lutx_train_top), neuron0 w00:
  step 0: w00=-12    momentum=12
  step 1: w00=-47    momentum=35
  step 2: w00=-115   momentum=68
  step 3: w00=-225   momentum=110
  step 4: w00=-385   momentum=160
  step 5: w00=-602   momentum=217
  step 6: w00=-882   momentum=280
  step 7: w00=-1231  momentum=349
```

Momentum accumulates and the weight accelerates — the training compute is a real
fixed-point datapath on the SoC, not modeled.

## Phase 5 scheduling experiments (measured in litex_sim, real cycles)

`accel_policy_sweep()` runs the mixed inference/training workload and measures
the proposal's E5/E6 trade-offs with the LiteX timer:

```
[E5] preemption-granularity sweep (partitioned ctx):
  policy                      p-max lat      elapsed  switches
  FIFO (run-to-completion)     180460 c     253969 c         5
  epoch boundary                88971 c     253885 c         5
  micro-batch boundary          31070 c     254277 c         5
  layer boundary                20375 c     255870 c         5
  -> finer granularity bounds inference latency at a small throughput cost.

[E6] context-switch cost (micro-batch granularity):
  partitioned BRAM : 202 cyc/switch (save sequencer state only)
  shared + spill   : 13894 cyc/switch (DMA 4096 B working set)
  -> partitioned is ~68x cheaper; spill admits larger training nets.
```

Inference p-max latency falls ~9x (180k -> 20k cyc) as preemption granularity
goes from run-to-completion to layer-boundary, with near-constant elapsed time
(cheap partitioned switches) -- the proposal's key OS trade-off. Training compute
is still modeled (see caveats); the scheduling, preemption and switch costs are
real, measured numbers.

A note on the design: `proc_yield` is a direct kernel call (context switch via
`proc_switch`), *not* an `ecall`. Switching tasks from inside the ecall trap
handler corrupts the single shared `mepc`/`mstatus` across tasks, so yields stay
out of the trap while `sys_infer`/`sys_model_commit` (which don't switch) go
through `ecall`. Fixing that is exactly the next item.

## Next increments

Timer-driven *preemptive* CPU scheduling (context switch from the IRQ, saving
`mepc`/`mstatus` per task — cooperative today); real U-mode process isolation on
a PMP-enabled core; the training DMA-top so on-chip training is real (not
modeled); checkpoints; and a RAM-disk block device for MNIST.
