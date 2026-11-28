LUTOS: A Learning-Aware Operating System for On-FPGA LUT Network Training and Inference
Oct 17, 2026 · @Saigourav
Executive summary
LUTOS is a small operating system for a RISC-V soft-core FPGA SoC that treats neural models as first-class, versioned, preemptible kernel objects, and trains them on-chip with gradient descent. The whole system is demonstrated in simulation (no physical board) by training and deploying an MNIST classifier, then measuring latency, throughput, accuracy, context-switch cost and model-swap cost against clear baselines.
Thesis. By training LUT networks in a form that maps directly to an on-chip LUT overlay, neural models can be managed as OS resources (created, trained, checkpointed, versioned, hot-swapped and paged) and reconfigured at memory speed rather than bitstream speed.
What gets built.
A LiteX SoC with a VexRiscv core and a custom accelerator, LUTX, that runs binary LUT-network inference, relaxed forward passes and backward passes on one shared datapath.
A bilinear LUT-neuron training formulation whose parameters discretize directly into 2-input LUT truth tables.
The LUTOS kernel: processes, syscalls, a model manager, an accelerator scheduler with preemption, BRAM management, atomic model hot-swap and model paging.
A verification stack: PyTorch float reference, bit-exact fixed-point golden model, cocotb unit tests, full-SoC Verilator simulation, and Vivado synthesis for a Digilent Arty A7-100T target.
How it is demonstrated. An MNIST model is trained on-chip (verified bit-exact against the golden model), committed, and served to concurrent user processes while further training continues in the background, all inside the simulated SoC.
Headline metrics. Inference latency and throughput (software vs. bare-metal accelerator vs. LUTOS), on-chip training accuracy vs. float PyTorch, inference tail latency under concurrent training, accelerator context-switch cost, model hot-swap time vs. estimated partial-reconfiguration time, and FPGA resource, timing and power estimates.
Honest scope. All results come from simulation and synthesis. Full-length MNIST training runs on the bit-exact golden model; the RTL is verified to match it step for step. On-board bring-up is future work.
Background and prior art
Two lines of work meet here, and neither covers the combination: LUT networks give FPGA-native inference but are trained offline on GPUs, and FPGA operating systems manage hardware but treat accelerator functions as fixed.
LUT networks. These networks replace multiply-accumulate neurons with small Boolean functions that map one-to-one onto FPGA lookup tables, so inference becomes a few cycles of pure logic.
LogicNets (Umuroglu et al., 2020) trains sparse, quantized networks and converts each neuron to a truth table.
PolyLUT and NeuraLUT (Andronic and Constantinides, 2023 and 2024) put richer functions (polynomials, small sub-networks) inside each LUT.
Differentiable logic gate networks (Petersen et al., 2022; convolutional variant 2024) relax each 2-input gate into a softmax mixture of all 16 Boolean gates and train end to end with gradient descent.
Differentiable Weightless Neural Networks (Bacellar et al., 2024) train LUT contents directly with approximate gradients.
All of these train in floating point on a GPU and emit a fixed circuit. Retraining means resynthesis.
FPGA operating systems. Running an OS on an FPGA is established practice.
Linux, Zephyr and FreeRTOS run on soft cores such as VexRiscv and NEORV32 and treat accelerators as ordinary devices behind drivers.
BORPH (So and Brodersen) gives hardware designs a Unix process abstraction.
ReconOS (Lübbers and Platzner) models hardware modules as threads that share the software thread API.
Coyote (Korolija, Roscoe and Alonso, OSDI 2020) adds virtual memory, isolation and multi-tenancy over partially reconfigurable regions.
In these systems the unit of change is a bitstream, so swapping what the hardware computes takes a reconfiguration, and the OS schedules coarsely around it.
The gap. No system treats a learning model as an OS-managed object that is trained on the chip, versioned, checkpointed, preempted and swapped while it serves requests. LUTOS targets that gap, and its contribution is the co-design that makes it cheap: a training formulation whose parameters are LUT contents, held in an overlay the kernel can rewrite in microseconds.
What makes LUTOS unique, and why it fits the neural landscape
LUTOS is distinct because every one of its core abstractions depends on the managed resource being a learning model whose parameters are LUT contents. Swap LUTX for a generic matrix-multiply accelerator and these features stop making sense, which is the test of a genuinely co-designed OS.
Property
Linux on a soft core
BORPH / ReconOS
Coyote
LUTOS
Unit the OS manages
Processes, devices
Hardware processes or threads
Virtual FPGA regions
Models, plus processes
How the accelerator function changes
Fixed at synthesis
Bitstream load
Partial reconfiguration
Truth-table writes to an overlay
Time scale of a change
Not possible
Bitstream scale
Bitstream scale (ms)
Memory-write scale (µs, to be measured)
On-chip training
No
No
No
Yes, gradient descent
Versioned, atomically swapped models
No
No
No
Yes
Preemptible accelerator jobs with saved context
No
Limited
Limited
Yes, at layer or micro-batch boundaries
The five distinguishing features.
Memory-speed reconfiguration. A model swap is a DMA of truth tables into an overlay bank, not a bitstream load. This makes it cheap enough to time-multiplex many models on one fabric, the way a CPU multiplexes processes.
Models as kernel objects. Each model has an owner, access rights, a lifecycle (created, training, paused, trained, deployed, retired), a version counter and statistics. The model is to LUTOS what the file is to Unix.
Preemptible on-chip training. Training jobs yield the engine to latency-sensitive inference at defined boundaries. Because a LUT neuron's state is four parameters, an accelerator context switch has a small, bounded cost that can be measured and traded off.
Consistency for learning systems. A model_commit swaps double-buffered truth tables atomically, so every inference request sees exactly one complete model version. This invariant does not exist when an accelerator's function is fixed.
Learning-aware policy. The scheduler reads training signals: it raises training priority while validation accuracy improves, lowers it on a loss plateau, and commits a new version automatically when it beats the deployed one.
Fit for the neural landscape.
Edge and ultra-low-latency inference. LUT networks already serve where nanosecond-scale latency matters, such as particle-physics triggers and network intrusion detection. LUTOS adds safe multi-tenant sharing of that capability.
On-device and continual learning. Data distributions drift; a device that can fine-tune and hot-swap its own models without a host GPU or resynthesis stays accurate in place.
Model serving as an OS problem. Versioning, rollback, isolation between tenants and scheduling of mixed training and inference workloads are today handled by datacenter serving stacks. LUTOS brings those ideas down to a single chip.
Energy. Binary LUT inference avoids multipliers entirely; the training engine uses only small fixed-point multiply-adds, which keeps power low (estimated from Vivado reports).
Hardware architecture
The SoC is a LiteX design with one VexRiscv core and the LUTX accelerator on a shared Wishbone bus, targeting the Digilent Arty A7-100T (XC7A100T: about 63k LUTs, 240 DSP slices, 4.9 Mbit block RAM) and simulated in Verilator.

LUTOS SoC and LUTX accelerator internals
The CPU programs LUTX through its CSRs over the bus; one PE array switches between binary inference (reading the overlay banks) and relaxed forward and backward passes (reading the BRAM banks).
SoC components.
CPU: VexRiscv, RV32IMA, machine and user modes, PMP enabled for process isolation. NEORV32 is the fallback if the chosen VexRiscv configuration lacks PMP.
Memory: on-chip SRAM for the kernel; DRAM (LiteDRAM, simulated model) for user memory, datasets and spilled model state.
Peripherals: UART console, timer (machine timer interrupt for preemption), LiteX interrupt controller, cycle counters.
LUTX accelerator: the custom block described below, with a bus-master DMA port into DRAM and one interrupt line.
LUTX internals. One time-multiplexed datapath of P processing elements (PEs) serves three modes, so inference and training share hardware.
Binary inference mode: each PE reads two input bits and a 4-bit truth table, and outputs one bit. N neurons take about N/P cycles.
Relaxed forward mode: each PE performs the bilinear interpolation of Section 5 in 16-bit fixed point (three multiply-adds) and stores the activation for backprop.
Backward and update mode: each PE computes input gradients and parameter gradients, scatter-adds input gradients into the previous layer, and applies the optimizer update.
Supporting blocks:
Connectivity BRAM: two input indices per neuron (fixed random sparse wiring, generated from a seed).
Parameter BRAM: four 16-bit parameters per neuron, plus momentum.
Activation BRAM: relaxed activations for the current micro-batch.
Gradient BRAM: 32-bit accumulators, banked to reduce scatter-add conflicts.
Sigmoid ROM: a 256-entry piecewise-linear table converting parameters to probabilities.
Overlay truth-table banks A and B: double-buffered binary truth tables for the deployed model; a bank-select register flips atomically.
Class head: per-class popcount over the last layer, plus argmax for inference.
Context port: streams engine state to or from DRAM for preemption.
Register map (memory-mapped CSRs).
Offset
Register
Purpose
0x00
CTRL
start, abort, mode (infer, fwd-relaxed, backward, update)
0x04
STATUS
busy, done, error, current layer
0x08
IRQ_EN
interrupt enables (done, error, chunk-boundary)
0x0C
IRQ_STAT
interrupt status, write 1 to clear
0x10
MODEL_DESC
DRAM address of the model descriptor (topology, buffer addresses)
0x14
IN_ADDR
DRAM address of the input batch
0x18
OUT_ADDR
DRAM address of outputs or class scores
0x1C
BATCH
micro-batch size
0x20
LAYER_RANGE
first and last layer for this job chunk (preemption granularity)
0x24
LR
learning rate, fixed point
0x28
MOMENTUM
momentum coefficient, fixed point
0x2C
ACTIVE_BANK
overlay bank select (atomic flip)
0x30
VERSION
version tag of the active bank
0x34
CTX_ADDR
DRAM address for context save or restore
0x38
CTX_CMD
save, restore
0x3C
CYCLES
busy-cycle performance counter
0x40
STALLS
stall cycles from DMA or BRAM conflicts
Hardwired variant. For comparison, a second build compiles one trained MNIST model directly into fixed, pipelined logic (one LUT per neuron, no overlay). It is the latency and resource lower bound, and it cannot be retrained or swapped.
On-chip training formulation
Each neuron is a soft 2-input LUT whose four parameters become its truth table after training, so training needs only fixed-point multiply-adds and its output is directly deployable to the overlay.
Why not the 16-gate softmax. A differentiable logic gate neuron mixes 16 gates with a softmax, which needs 16 exponentials per neuron per step. But for inputs a, b in [0, 1], the mixture's output depends only on the probability of outputting 1 at each of the four input corners. LUTOS parametrizes those four probabilities directly, which removes the softmax and cuts parameters per neuron from 16 to 4. The optimization dynamics differ from the original parametrization, so Phase 0 validates accuracy in PyTorch before any RTL is written, and a literature check on compact gate parametrizations precedes any novelty claim.
Forward pass. Each neuron holds parameters w00, w01, w10, w11, with corner probabilities obtained through a sigmoid:
q_{ij} = \sigma(w_{ij}), \qquad y = q_{00}(1-a)(1-b) + q_{01}(1-a)\,b + q_{10}\,a(1-b) + q_{11}\,ab
In hardware this is two nested linear interpolations (three multiply-adds):
u = q_{00} + a\,(q_{10} - q_{00}), \quad v = q_{01} + a\,(q_{11} - q_{01}), \quad y = u + b\,(v - u)
Backward pass. Given the upstream gradient g = ∂L/∂y:
\frac{\partial y}{\partial a} = (1-b)(q_{10}-q_{00}) + b\,(q_{11}-q_{01}), \qquad \frac{\partial y}{\partial b} = v - u
\frac{\partial L}{\partial w_{ij}} = g \cdot c_{ij}(a,b) \cdot q_{ij}(1-q_{ij}), \quad c_{00}=(1-a)(1-b),\; c_{01}=(1-a)b,\; c_{10}=a(1-b),\; c_{11}=ab
Input gradients g × ∂y/∂a and g × ∂y/∂b are scatter-added into the previous layer's gradient accumulators. Two neurons that read the same input collide; LUTX banks accumulators by index and serializes conflicts, counting the stalls.
Output head and loss. The last layer's neurons split evenly into 10 class groups. Each class score is the group's sum of activations divided by a temperature τ, followed by softmax cross-entropy. The VexRiscv computes the loss and the 10 output gradients in software (10 exponentials per sample), then hands them to LUTX for backprop. This split is itself a kernel decision: the CPU does the cheap, irregular part, the engine the bulk.
Number formats.
Quantity
Format
Notes
Activations a, b, y
unsigned Q0.16
range [0, 1]
Parameters w
signed Q4.12
range about ±8
Probabilities q
unsigned Q0.16
from the sigmoid ROM
Gradient accumulators
signed 32-bit
wide to avoid overflow in scatter-add
Momentum
signed Q4.12
one per parameter
Small gradients underflow in 16-bit arithmetic. Mitigations, evaluated in the golden model: stochastic rounding on parameter updates, a power-of-two loss scale, and the wide accumulators.
Optimizer. SGD with momentum in hardware (one multiply-add per parameter). Adam, as used in the original logic-gate work, needs division and square roots; the golden model measures the accuracy gap between the two, and a power-of-two Adam approximation is the fallback if the gap is large.
Discretization. After training, each neuron's truth table is T(i, j) = 1 if q_ij ≥ 0.5, else 0. The four bits per neuron are exactly what the overlay stores. The accuracy drop between the relaxed and discretized model is a reported metric.
Extension. The same idea generalizes to k-input LUTs by multilinear interpolation over 2^k corners (k = 6 matches the Artix-7's native LUT6), at 2^k parameters per neuron. LUTOS starts at k = 2; k = 4 is an optional experiment.
OS architecture
LUTOS is a small monolithic kernel in C and RISC-V assembly: the CPU-facing half is a conventional preemptive kernel, and the accelerator-facing half adds a model manager, an accelerator scheduler and an on-chip memory manager that together make models first-class resources.
Kernel layers
Boot and HAL: reset vector, trap entry and exit, timer and external interrupt dispatch, CSR access, cycle counters.
Process manager: process control blocks, user-mode processes, round-robin with priorities on the CPU, ecall-based syscalls, blocking and wakeup.
Memory manager: a page allocator for DRAM, PMP regions per process (user code, user data, shared accelerator buffers), and a separate allocator for on-chip BRAM.
Model manager: the model table, lifecycle state machine, access rights, versions, checkpoints, overlay residency.
Accelerator scheduler: job queues for inference and training, preemption, accelerator context switching, learning-aware policy.
LUTX driver: CSR programming, DMA descriptor setup, interrupt handling, performance counter collection.
Storage: a RAM-disk block device holding MNIST in a flat binary format (binarized images plus labels), read through simple file descriptors.
Telemetry: a kernel trace buffer of timestamped events (job submit, start, preempt, resume, finish, swap) exported over UART for the evaluation scripts.
The model object
struct model {  int       id;  int       owner_pid;  uint8_t   acl[MAX_PROCS];     // INFER | TRAIN | COMMIT | GRANT bits  enum mstate state;            // CREATED, TRAINING, PAUSED, TRAINED, DEPLOYED, RETIRED  struct topo topo;             // layers, widths, wiring seed, class groups, tau  paddr_t   params;             // DRAM: w and momentum (training copy)  paddr_t   tables[2];          // DRAM: discretized truth tables, double-buffered  uint32_t  version;            // increments on every commit  int       overlay_slot;       // -1 if not resident  struct ckpt ckpt;             // last checkpoint: params, step, rng state  struct mstats stats;          // loss curve, val accuracy, infer count};

model lifecycle · 6 states
Preemption moves a training model between TRAINING and PAUSED; a deployed model can return to training for fine-tuning while its last committed version keeps serving.
Accelerator scheduler
Two job classes share LUTX:
Inference jobs (latency class): short, high priority, carry a model id and an input buffer.
Training jobs (throughput class): long-running, split into chunks of configurable granularity G (a layer range of one micro-batch, a full micro-batch, or a whole epoch).
The scheduler runs at every chunk-boundary interrupt and on every new submission. Policies compared in the evaluation:
Policy
Rule
Expected behavior
FIFO run-to-completion
jobs run in arrival order, never preempted
baseline; inference tail latency explodes during training
Priority, epoch boundary
inference first, training yields only between epochs
little better than FIFO
Priority, micro-batch boundary
inference first, training yields between micro-batches
bounded latency, low switch cost
Priority, layer boundary
inference first, training yields between layers
lowest latency, highest switch cost
Learning-aware
priority as above, plus training share set from learning progress
same latency, less wasted training time
Learning-aware policy. Every K micro-batches the kernel evaluates validation accuracy on a held-out slice. If accuracy rose by more than δ, training's time share goes up and the kernel may auto-commit; if loss has plateaued (slope below ε over a window), training's share decays and the job can be paused or completed early.
Accelerator context switching
When training is preempted, the kernel saves the engine's sequencer state (layer index, sample index, mode) and whatever BRAM state an inference job would overwrite. Two strategies are compared:
Partitioned BRAM: training and inference own disjoint BRAM regions, so a switch saves only sequencer registers. Cheap switches, smaller maximum training network.
Shared BRAM with spill: training may use nearly all BRAM; on preemption the context port spills parameters, momentum and in-flight activations to DRAM. Larger networks, costlier switches.
Preempting at a micro-batch boundary means activations need not be saved at all, which is why granularity G and strategy interact; the evaluation measures the full grid.
On-chip memory manager
BRAM is the scarcest resource. The kernel manages it as banks with a buddy allocator, admits a training job only if its working set fits (parameters, momentum, gradients, activations for its batch size), and otherwise reduces the batch size or spills. Allocation decisions and fragmentation are logged.
Atomic hot-swap
model_commit discretizes the current parameters into truth tables, DMAs them into the inactive overlay bank, then flips ACTIVE_BANK and increments VERSION at a job boundary. Every inference job records the version it ran on. The invariant checked in tests: no job ever reads a mix of two versions. The swap's critical section is a single register write, so serving downtime should be near zero; the measured cost is the table write time, which overlaps with serving.
Model paging
The overlay holds S model slots (S = 2 to 4, set by resources). Models' truth tables live in DRAM; an inference request for a non-resident model is a slot miss, served by DMA-loading the tables and evicting the least recently used model. Miss penalty is compared with the estimated time to load an equivalent partial bitstream through ICAP (7-series ICAP: 32 bits at 100 MHz, about 400 MB/s, times the measured partial bitstream size).
Syscall interface
Syscall
Purpose
model_create(spec)
allocate a model object from a topology spec, return its id
model_destroy(mid)
retire a model and free its resources
model_grant(mid, pid, rights)
give another process INFER, TRAIN or COMMIT rights
train_submit(mid, fd, cfg)
start a training job (dataset file, epochs, batch, lr, G)
train_status(jid, *st)
read step, loss, validation accuracy, state
train_pause(jid) / train_resume(jid)
explicit control
train_checkpoint(jid)
persist parameters and progress to DRAM
model_commit(mid)
discretize and hot-swap a new version into service
infer(mid, in, out, n)
blocking batch inference
infer_async(mid, in, out, n, *tk) and wait(tk)
non-blocking inference, completion by interrupt
acc_stats(*s)
accelerator counters for evaluation
Isolation
Each process can touch only its own memory and the accelerator buffers the kernel mapped for it through PMP. Only the kernel programs LUTX CSRs. A process without INFER rights on a model cannot read its outputs; without COMMIT rights it cannot change what other processes are served.
Toolchain and code structure
Everything runs on a laptop with open-source tools plus the free edition of Vivado; the repository separates the model, hardware, kernel and evaluation so each can be tested alone.
Layer
Tools
Language
Float reference training
PyTorch
Python
Bit-exact golden model
NumPy, optionally a C port for speed
Python, C
SoC and accelerator RTL
LiteX (Migen), VexRiscv, hand-written LUTX
Python, Verilog
RTL unit tests
cocotb with Verilator
Python
Full-system simulation
litex_sim (Verilator), GTKWave for waveforms
C++, Python
Fast functional emulation
Renode, with LUTX as a Python peripheral backed by the golden model
C#, Python
Kernel and userspace
riscv32 GCC toolchain, GDB
C, RISC-V assembly
Synthesis and power
Vivado (free edition) for XC7A100T; Yosys for quick checks
Tcl
Evaluation
trace parser, plotting scripts
Python
Repository layout.
lutos/  model/    reference/       # PyTorch bilinear-LUT network, training, discretization    golden/          # bit-exact fixed-point model of LUTX (forward, backward, update)    export/          # weights -> truth tables, hardwired Verilog generator, descriptors  hw/    lutx/            # accelerator RTL: PEs, BRAM banks, DMA, CSRs, overlay banks    soc/             # LiteX SoC definition (VexRiscv + LUTX + DRAM + UART + timer)    hardwired/       # generated fixed-logic MNIST model for the baseline build    tests/           # cocotb tests comparing RTL against golden/  kernel/    arch/            # boot, traps, PMP, timer, interrupts    proc/            # processes, CPU scheduler, syscalls    mm/              # DRAM pages, BRAM buddy allocator    model/           # model table, lifecycle, versions, checkpoints, paging    accel/           # accelerator scheduler, context switch, learning-aware policy    drivers/         # lutx.c, uart.c, ramdisk.c    trace/           # telemetry events  user/    lib/             # syscall wrappers, fixed-point helpers    apps/            # mnist_serve, mnist_train, sw_infer, bench_* programs  data/              # MNIST conversion to the RAM-disk image  sim/               # scripts: renode, verilator runs, waveform dumps  synth/             # Vivado projects and report extraction  eval/              # experiment runners, trace parsing, plots, tables  docs/
Key coding rules.
The golden model is the single source of truth for arithmetic: RTL, Renode peripheral and the software baseline all compare against it.
Every fixed-point operation (rounding mode, saturation, stochastic-rounding RNG) is specified once in golden/ and mirrored exactly in RTL.
The stochastic-rounding RNG is a seeded LFSR, so runs are reproducible and bit-exact comparison remains possible.
All timing measurements use cycle counters (mcycle on the CPU, CYCLES on LUTX), never wall-clock time.
Simulation and verification methodology
Without a board, credibility comes from a chain of models where each level is checked against the one above it, and every claim in the report names the level it was measured at.
Level
What runs
Speed
Used for
L0 Float reference
PyTorch on a laptop
fastest
accuracy ceiling, hyperparameters, formulation check
L1 Golden model
bit-exact fixed-point model
fast
full on-chip training runs, fixed-point accuracy, optimizer and rounding studies
L2 Functional emulation
Renode: real kernel binary, LUTX as golden-model peripheral
fast
kernel development, scheduling experiments at full model size
L3 RTL simulation
Verilator: full SoC, real LUTX RTL, real kernel
slow
cycle-exact latency, context-switch and swap costs, bit-exactness
L4 Synthesis
Vivado for XC7A100T
offline
LUTs, FFs, BRAM, DSP, Fmax, power estimate
Verification steps.
Unit level (cocotb): each PE mode is driven with random inputs and compared bit for bit with golden/. Covers interpolation, gradients, sigmoid ROM, scatter-add conflicts, optimizer update, discretization.
Engine level: a full training step on a small network (for example 196 inputs, 3 layers of 256 neurons, batch 8) is run in RTL and in the golden model; all parameters must match exactly after each step.
System level: the kernel trains, commits and serves in Verilator; outputs, version tags and final parameters are compared with an L1 replay of the same job sequence.
Invariant tests: no inference job observes a mixed version; a preempted and resumed training job ends with parameters identical to an uninterrupted run; PMP faults fire on cross-process access.
Bridging the speed gap. Full-SoC RTL simulation is slow (expect well under the target clock rate; the actual simulated cycles per second is measured and reported). So:
Cycle costs (per-step latency, switch and swap costs) come from L3, which is exact.
Accuracy from full 60,000-image training comes from L1, which is bit-identical to L3 by verification steps 2 and 3.
Long-running scheduling experiments run at L2 with the latency of each accelerator operation calibrated from L3 measurements.
Waveform evidence. For the report, capture GTKWave traces of: a binary inference pass; one PE's forward and backward computation; a preemption (chunk-boundary interrupt, context save, inference job, restore); and the overlay bank flip during a commit.
Synthesis. Run Vivado for both the LUTX build and the hardwired build, at a target clock of 100 MHz first. Report utilization, worst negative slack and achieved Fmax, and the power report's dynamic power. Energy per inference and per training step is power multiplied by L3 cycle counts at the achieved clock.
MNIST demonstration plan
The demo trains an MNIST LUT network on the simulated chip, commits it, and serves it to concurrent processes while training continues, using a full-size network at L1/L2 and a scaled-down one for cycle-exact runs at L3.
Data preparation.
Split: 55,000 training images, 5,000 validation images (used by the learning-aware policy and for commit decisions), 10,000 test images.
Encoding: pixels scaled to [0, 1] and binarized at 0.5, giving 784 input bits. Optional: thermometer encoding with 2 thresholds (1,568 bits) if accuracy needs it.
Packed into the RAM-disk image as bit-packed rows plus a label array; the scaled config uses 2×2 average pooling to 14×14 (196 bits) before binarizing.
Network configurations.
Config
Inputs
Layers (neurons)
Class groups
Batch
Used at
Full
784
2000, 2000, 2000, 2000
10 × 200
8
L0, L1, L2
Scaled
196
512, 512, 500
10 × 50
8
L3 (and L1 for cross-checks)
Wiring: each neuron draws its two inputs uniformly at random from the previous layer, from a fixed seed stored in the model spec. Hyperparameters (τ, learning rate, momentum, epochs) are tuned at L0, then frozen.
Accuracy goal. Working goal of at least 95% discretized test accuracy for the full config, to be confirmed or revised after the Phase 0 reference run. The scaled config's target is set at the same time.
BRAM budget (full config, estimate). About 256 bits of training state per neuron (four parameters, four momenta, four 32-bit gradient accumulators) gives roughly 2.0 Mbit for 8,000 neurons; activations for a batch of 8 add about 1.0 Mbit; wiring and both overlay banks add about 0.25 Mbit. Total near 3.3 Mbit of the XC7A100T's 4.9 Mbit, leaving room for the scaled inference model and FIFOs. The partitioned-BRAM strategy may force batch 4; this is part of the evaluation.
Demo scenarios.
D1, deploy and serve. A model trained at L0, discretized and exported, is loaded through model_create and model_commit and served by infer to a user process classifying the test set. Shown at L3 with the scaled config: UART log of predictions, accuracy, cycles per image, and a waveform of one inference.
D2, train on chip. train_submit trains from random initialization. At L3 (scaled config): a few hundred steps with loss decreasing on the console, bit-exact against L1. At L1 (full config): complete training to final accuracy, with the loss and accuracy curves.
D3, train while serving. Process A streams test images through infer_async while process B fine-tunes the deployed model. The scheduler preempts training for each inference job; every K micro-batches, validation improvements trigger an automatic model_commit. Shown: served accuracy rising over time version by version, and inference latency staying bounded. Scaled config at L3, full config at L2.
D4, model paging. Two or more models (for example the MNIST classifier plus a second MNIST model with a different wiring seed or a reduced input encoding) share fewer overlay slots than models. Requests alternate between them; the kernel pages truth tables in and out. Shown: slot hit rate, miss penalty in cycles, and the comparison with partial-reconfiguration time.
Demo deliverables. A recorded screen capture of D1 and D3 running in Verilator, waveform screenshots, the trace-derived plots, and the synthesis report summary.
Evaluation plan
The evaluation answers four questions: is on-chip training accurate, is the accelerator fast, what does the OS cost and buy, and is memory-speed reconfiguration really faster than bitstream reconfiguration. Each experiment states a hypothesis in advance.
Metrics
Category
Metric
Unit
Measured at
Accuracy
test accuracy, relaxed and discretized
%
L0, L1
Accuracy
discretization drop (relaxed minus discretized)
percentage points
L1
Accuracy
fixed-point gap vs. float (L1 minus L0)
percentage points
L0, L1
Inference
latency per image
cycles, µs at Fmax
L3
Inference
throughput
images/s at Fmax
L3
Inference
tail latency (p50, p99) under concurrent training
cycles
L3, L2
Training
cycles per training step; time per epoch
cycles, s at Fmax
L3, extrapolated
Training
scatter-add stall fraction
% of busy cycles
L3
OS overhead
syscall + driver cost vs. bare-metal call
cycles
L3
OS overhead
interrupt-driven vs. polling CPU utilization
%
L3
Context switch
save + restore cost per strategy and granularity
cycles
L3
Context switch
training throughput lost to preemption
%
L2
Hot-swap
table write time; serving gap during swap
cycles
L3
Paging
slot hit rate; miss penalty
%, cycles
L3, L2
Reconfiguration
overlay swap time vs. estimated partial-reconfiguration time
µs
L3, L4
Hardware
LUTs, FFs, BRAM, DSP; Fmax; dynamic power
count, MHz, W
L4
Energy
energy per inference; per training step
µJ
L3 + L4
Baselines
SW-infer: binary LUT-network inference in C on the VexRiscv, bit-sliced (32 neurons per word), no accelerator.
SW-train: fixed-point training step in C on the VexRiscv, run on a small subset and extrapolated per step.
BM-LUTX: the same accelerator driven by a bare-metal program, no OS. Isolates OS overhead.
Hardwired: the fixed-logic MNIST build. Latency and resource lower bound, no retraining or swapping.
PyTorch float: accuracy ceiling for the same formulation, and the original 16-gate logic-gate formulation as a second reference.
Partial reconfiguration (estimated): partial bitstream size for a region holding the hardwired model, from Vivado, divided by ICAP bandwidth.
Published LUT networks on MNIST: accuracy and latency from the literature, for qualitative positioning only, since platforms differ.
Experiments
ID
Experiment
Varied
Hypothesis
E1
Formulation accuracy
16-gate vs. bilinear 4-parameter; Adam vs. SGD+momentum
bilinear reaches comparable accuracy; SGD gap is small after tuning
E2
Fixed-point training
rounding mode (nearest vs. stochastic), loss scale, accumulator width
stochastic rounding closes most of the gap to float
E3
Inference speed
SW-infer vs. BM-LUTX vs. LUTOS vs. Hardwired; P = 4, 8, 16
LUTX is orders of magnitude faster than software; OS adds a fixed per-call cost
E4
Training speed
SW-train vs. LUTX; P
LUTX speedup scales near-linearly in P until BRAM ports or scatter-add conflicts limit it
E5
Mixed workload latency
5 scheduling policies; preemption granularity G
micro-batch preemption bounds p99 inference latency with small throughput loss
E6
Context switch cost
partitioned vs. spill BRAM; G
partitioned switches are near-free; spill allows larger models at higher switch cost
E7
Learning-aware policy
learning-aware vs. fixed priority, on the same time budget
same latency, better final served accuracy per unit of training time
E8
Hot-swap
model size; swap during load
serving gap is near zero; write time overlaps with serving
E9
Model paging
number of models vs. slots S; request pattern
miss penalty is far below estimated partial-reconfiguration time
E10
Resources and energy
Hardwired vs. LUTX (inference only) vs. LUTX (training)
training support costs extra BRAM and DSP but stays within the XC7A100T
Report figures and tables
Loss and accuracy curves: L0 float vs. L1 fixed point (E1, E2).
Inference latency and throughput bar chart across baselines (E3).
Training speedup vs. P (E4).
p99 inference latency vs. training throughput, one point per policy and granularity (E5): the key OS trade-off figure.
Context-switch cost table (E6).
Served accuracy over time with commit markers, learning-aware vs. fixed (E7).
Swap timeline from the trace: serving continues across the bank flip (E8).
Overlay swap vs. partial reconfiguration on a log scale (E9).
Utilization, Fmax, power and energy table (E10).
Milestones and timeline
The plan runs 10 weeks in seven gated phases, ordered so that the project is complete and presentable from gate G3 onward and every later phase only adds to it.

build plan · 7 phases over 10 weeks, one gate each
If the deadline is shorter, drop Phase 5 first, then shrink Phase 4 to a single preemption policy; Phases 0 to 3 plus a reduced Phase 6 remain a full project.
Open question: submission deadline and team size, which decide whether Phase 5 stays in the proposal.
Risks and mitigations
The biggest risks are the new training formulation and simulation speed; both have fallbacks that keep a complete project at every phase gate.
Risk
Likelihood
Impact
Mitigation
Bilinear 4-parameter neurons train worse than the 16-gate formulation
medium
high
caught in Phase 0 before RTL; fallback: train 16-gate logits on the CPU side and hand LUTX the derived q values each step, or use thermometer inputs and wider layers
Fixed-point gradients underflow, training stalls
medium
high
stochastic rounding, loss scaling, 32-bit accumulators; all tuned in the golden model first
Full-SoC Verilator runs too slow
high
medium
scaled config at L3; full config at L1 and L2; cycle costs calibrated from L3
BRAM too small for the full config with training
medium
medium
smaller batch, spill strategy, or fewer neurons; the trade-off is itself a result
Scatter-add conflicts throttle backprop
medium
low
banking by index; report the stall fraction honestly
Chosen soft core lacks PMP
low
medium
VexRiscv configuration with PMP, or NEORV32
Timing closure fails at 100 MHz
medium
low
report the achieved Fmax; pipeline the PE multiply-adds
Scope creep
high
high
strict phase gates; Phase 5 is optional and Phase 4 can shrink to one preemption policy
Scope statement for the report. All performance numbers are from cycle-exact RTL simulation or synthesis reports; accuracy numbers from full training come from a bit-exact fixed-point model verified against the RTL. Nothing has run on a physical FPGA; on-board bring-up, real DRAM timing and real I/O are future work.
References
Compiled from memory; verify titles, venues and years before final submission.
F. Petersen, C. Borgelt, H. Kuehne, O. Deussen. Deep Differentiable Logic Gate Networks. NeurIPS 2022.
F. Petersen et al. Convolutional Differentiable Logic Gate Networks. NeurIPS 2024.
Y. Umuroglu et al. LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throughput Applications. FPL 2020.
M. Andronic, G. Constantinides. PolyLUT: Learning Piecewise Polynomials for Ultra-Low Latency FPGA LUT-based Inference. FPT 2023.
M. Andronic, G. Constantinides. NeuraLUT: Hiding Neural Network Density in Boolean Synthesizable Functions. FPL 2024.
A. Bacellar et al. Differentiable Weightless Neural Networks. ICML 2024.
H. K.-H. So, R. Brodersen. A Unified Hardware/Software Runtime Environment for FPGA-Based Reconfigurable Computers using BORPH. ACM TECS, 2008.
E. Lübbers, M. Platzner. ReconOS: Multithreaded Programming for Reconfigurable Computers. ACM TECS, 2009.
D. Korolija, T. Roscoe, G. Alonso. Do OS Abstractions Make Sense on FPGAs? (Coyote). OSDI 2020.
F. Kermarrec et al. LiteX: an open-source SoC builder and library based on Migen Python DSL. OSDA 2019.
S. Gupta et al. Deep Learning with Limited Numerical Precision. ICML 2015 (stochastic rounding).
R. Cox, M. F. Kaashoek, R. Morris. xv6: a simple, Unix-like teaching operating system (RISC-V edition).
Y. LeCun, C. Cortes, C. Burges. The MNIST database of handwritten digits.
Tools: VexRiscv (SpinalHDL), NEORV32, Verilator, cocotb, Renode, Vivado, GTKWave.

