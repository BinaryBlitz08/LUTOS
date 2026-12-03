# Scheduling, preemption, context-switch, and paging policies

All measured on the PMP-enabled VexRiscv (`--cpu-variant secure`) in litex_sim,
with the LiteX timer (real cycles). The kernel's accelerator scheduler runs the
mixed inference/training workload, and the **scheduling, preemption,
context-switch and paging costs are real, measured numbers**.

## E5 — preemption granularity (inference latency vs training throughput)

| policy | p-max inference latency | elapsed | switches |
|--------|------------------------:|--------:|---------:|
| FIFO (run-to-completion) | 180460 cyc | 253969 cyc | 5 |
| epoch boundary           | 88971 cyc  | 253885 cyc | 5 |
| micro-batch boundary     | 31070 cyc  | 254277 cyc | 5 |
| layer boundary           | 20375 cyc  | 255870 cyc | 5 |

Finer preemption cuts inference tail latency **~9×** (180k → 20k cyc) while
elapsed time stays within ~1% — cheap partitioned switches make fine-grained
preemption nearly free. This is the key OS trade-off (E5).

## E6 — accelerator context-switch cost

| strategy | cost / switch | notes |
|----------|--------------:|-------|
| partitioned BRAM | 202 cyc | saves only the sequencer state |
| shared + spill   | 13894 cyc | DMAs a 4 KiB working set to DRAM |

Partitioned is **~68× cheaper**; the spill strategy costs more per switch but
admits larger training networks (shared BRAM). (E6)

## E7 — learning-aware vs fixed-priority commit policy

Same 24-chunk training budget, identical inference latency class:

- learning-aware: auto-commits a new version whenever validation accuracy
  improves — reached **version 7 (6 commits) during training**, so served
  accuracy rises version-by-version while training continues.
- fixed-priority: one commit at the end — **version 2 (1 commit)**; serving sees
  the improvement only after the whole job finishes.

Same inference latency, but learning-aware delivers accuracy to serving sooner. (E7)

## E9 — model paging (hit rate vs overlay slots)

3 models, a hot-model request pattern, LRU eviction:

| overlay slots S | hits/misses | hit rate |
|-----------------|-------------|---------:|
| 1 | 0 / 12 | 0% (thrashes — fewer slots than the working set) |
| 2 | 5 / 7  | 41% (the hot model stays resident) |
| 3 | 9 / 3  | 75% (all models resident; only cold misses) |

A model swap DMAs ~2.4 KiB of truth tables into the overlay bank (~7 µs at
400 MB/s) vs a ~90 KiB partial bitstream through ICAP (~225 µs) → **~32× faster**;
the payload is truth tables, not a bitstream. (E9; partial-bitstream size is an
estimate pending Vivado.)

## Status

Preemption, context-switch, and paging policies (E5, E6, E7, E9) are implemented
in the LUTOS kernel and evaluated in litex_sim. On-chip training compute runs on
the real `lutx_train_top` datapath, verified bit-exact in `hw/lutx`.
