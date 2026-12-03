# Accuracy

All numbers from software models (no FPGA). Seed 0.

## L0 — float reference (PyTorch)

| Config | Optimizer | Epochs | Relaxed test | Discrete test | Discretization drop |
|--------|-----------|--------|--------------|---------------|---------------------|
| scaled (196→512,512,500) | Adam lr=0.01 | 12 | 82.0% | 80.6% | 1.4 pp |
| full (784→4×2000)        | Adam lr=0.01 | 20 | 94.6% | 92.9% | 1.7 pp |

The full config reaches ~95% (still climbing at epoch 20), confirming the target
accuracy is attainable with the bilinear 4-parameter neuron.

## L1 — fixed-point golden model (NumPy), scaled config, 10 epochs, SGD+mom lr=1.0

| Rounding | Loss scale | Relaxed test | Discrete test | Drop |
|----------|------------|--------------|---------------|------|
| nearest    | 2^6 | 78.7% | 77.0% | 1.7 pp |
| stochastic | 2^6 | 77.7% | 75.5% | 2.3 pp |

Fixed-point (nearest) trails the float SGD ceiling by only a few points and
discretizes with the same ~1.7 pp drop. Stochastic rounding is *not* a free win
at loss-scale 2^6: gradients don't underflow there, so it only adds noise — it
is expected to help at lower loss scales / tighter precision.

Scatter-add stall fraction (two neurons sharing a source input): **74.7%** of
neuron-ops on the scaled config — motivates the banked gradient accumulators in
the LUTX engine.

## Cross-checks (tests/test_golden_vs_float.py)

- Forward class scores, golden vs float: **max abs err 2.9e-5**.
- Hand-derived fixed-point gradients vs PyTorch autograd: **cosine 0.9999–1.0000**,
  relative error 0.2–1.1% across all layers.

This establishes the golden model as the arithmetic source of truth — the LUTX
RTL is checked bit-for-bit against it.

## Key findings

1. **Formulation trains and discretizes**: confirmed trainable to ~95% (full),
   with a small discretization drop.
2. **Optimizer**: Adam escapes the q≈0.5 init plateau at lr≈0.01; SGD+momentum
   (the hardware optimizer) needs lr≈1.0 but then trains fine.
3. **Fixed-point underflow** is real — it surfaced as weights frozen when the
   Q0.16→Q4.12 update step rounded sub-quantum gradients to zero. Fixed with
   correct loss-scale bookkeeping.
4. **Overlay payload**: full model = 8000 neurons × 4 bits = **4000 bytes**. A model
   swap is a 4 KB DMA — the basis of the memory-speed-reconfiguration claim.
