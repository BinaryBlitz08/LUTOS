# LUTX RTL (Phase 3)

Synthesizable Verilog for the LUTX datapath, verified **bit-exact against the
Phase-1 golden model** with cocotb + Verilator. The golden model is the
arithmetic contract (`model/golden/`); every module here is checked to match it
exactly, so L1 accuracy results carry over to L3 by construction.

## Modules (`rtl/`)

| Module | Function | Golden ref | Test |
|--------|----------|-----------|------|
| `sigmoid_rom.v` | 256-entry PWL sigmoid, w(Q4.12)→q(Q0.16) | `sigmoid_q` | `test_sigmoid_rom` |
| `lutx_pe_fwd.v` | relaxed forward (bilinear interp + ROMs) | `GoldenLUTNet.forward` | `test_pe_fwd` |
| `lutx_pe_bwd.v` | backward: input grads + 4 param grads | golden backward | `test_pe_bwd` |
| `lutx_update.v` | SGD+momentum parameter update | golden optimizer | `test_update` |
| `lutx_pe_infer.v` | binary truth-table inference + discretize | `forward_discrete`, `truth_tables` | `test_infer` |
| `lutx_neuron.v` | engine-level: bwd PE + accumulators + update over a micro-batch | one golden step | `test_neuron` |
| `lutx_layer_infer.v` | **layer engine**: sequencer + connectivity/overlay BRAMs + class head | `forward_discrete` | `test_layer_infer` |
| `lutx_layer_fwd.v` | **layer engine**: sequencer + param/activation BRAMs | `GoldenLUTNet.forward` | `test_layer_fwd` |
| `lutx_layer_bwd.v` | **layer engine**: backward + **scatter-add** into banked gradient accumulators | golden layer backward | `test_layer_bwd` |
| `lutx_infer_top.v` | **DMA + CSR-top**: descriptor parse, DMA, multi-layer sweep, class head, result write-back | `forward_discrete` (full MNIST) | `test_infer_top` |
| `lutx_train_top.v` | **training DMA-top**: per-layer backward + SGD/momentum update + input-grad write-back (real on-chip training) | golden layer backward + optimizer | `test_train_top` |

`sigmoid_rom.mem` is generated from the golden table (`sigmoid_table()`), so the
ROM can never drift from the model.

## Verification status

- ✅ **Unit level** (proposal's verification step 1): each arithmetic block driven
  with thousands of random inputs, compared bit-for-bit with the golden Python
  op. Rounding (round-half-up), saturation and the ROM all match exactly.
- ✅ **Engine level, single neuron**: a clocked datapath accumulates the four
  parameter gradients over a random-size micro-batch and applies one SGD+momentum
  update; final `w` and momentum match a full golden step over 200 batches.
- ✅ **Engine level, full layer** (step 2): the sequencer streams N neurons
  through a shared PE with real BRAM banks (connectivity, params, activations,
  overlay, banked gradient accumulators):
    - inference: 3 images × 3 layers, every output bit matches `forward_discrete`,
      cycles == N per layer;
    - forward: 2 images × 3 layers of Q0.16 activations bit-exact;
    - backward: a 4-sample micro-batch — param-grad accumulators **and** the
      scatter-added input gradients bit-exact vs golden.
- ✅ **Top integration (inference)**: `lutx_infer_top.v` adds the Wishbone DMA and
  the CSR-top sequencer — descriptor parse, per-layer DMA into the engine, layer
  sweep, class head, prediction write-back. `test_infer_top.py` classifies MNIST
  images end-to-end over a memory bus, bit-exact vs `forward_discrete`.
- ✅ **System level**: wrapped as a LiteX peripheral (`hw/soc/lutx_infer_core.py`)
  and run in `litex_sim` — a VexRiscv SoC boots the BIOS in Verilator and the CPU
  drives LUTX (CSRs + DMA) to a correct prediction (`hw/soc/litex_sim_demo.md`).
- ✅ **Training top** (`lutx_train_top.v`): a real on-chip training step for a
  layer — DMA the layer in, run the backward engine, apply the SGD+momentum
  update per parameter, write back new weights/momentum and the input gradients
  (the upstream `g` for the previous layer). Bit-exact vs golden. The kernel
  sequences layers (forward via `lutx_layer_fwd` produces each layer's inputs);
  wiring it into the SoC as a peripheral (like `lutx_infer_core.py`) replaces the
  accelerator scheduler's *modeled* training with the real datapath.
- ⬜ **Remaining**: the SoC/kernel wiring of `lutx_train_top`, plus overlay
  double-buffering and context save/restore.

## Run

```bash
python -m pytest hw/lutx/tests/ -q           # all bit-exact RTL checks
```

## Synthesis estimate (Yosys `synth_xilinx`, XC7A100T)

One `lutx_pe_fwd` (with 4 inlined sigmoid ROMs): **~2000 LUTs, 10 DSP48E1, 81
CARRY4**. With 240 DSPs on the Arty A7-100T that bounds a naive P≈24; the
proposal's P=8/16 fits comfortably. (The 4 per-PE ROM multipliers are the obvious
first thing to share — a Phase-3 optimization once the layer sequencer exists.)
Full timing/power/utilization is Phase L4 (Vivado).
```
yosys -p "read_verilog hw/lutx/rtl/sigmoid_rom.v hw/lutx/rtl/lutx_pe_fwd.v; \
          synth_xilinx -top lutx_pe_fwd -flatten; stat"
```
