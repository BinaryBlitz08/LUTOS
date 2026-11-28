# LUTX end-to-end in litex_sim (CPU-driven)

LUTX is integrated into a LiteX SoC (VexRiscv + LiteDRAM + UART + LUTX) that
builds and boots in the Verilator-based `litex_sim`. LUTX appears as a CSR
peripheral at `0xf0001000` plus a Wishbone bus master that DMAs from DRAM.

The CPU drives a full inference: it writes a model + input into DRAM, programs
LUTX's CSRs, starts it, and reads the predicted class LUTX writes back — all
inside the simulated SoC.

## Build + run

```bash
# the litex namespace-package needs this exact PYTHONPATH; C++17 for Verilator 5.x
CXXFLAGS=-std=c++17 PATH=~/lutos-env/bin:$PATH PYTHONPATH=~/litex/litex \
  ~/lutos-env/bin/python -m hw.soc.run_litex_sim --with-sdram --threads 4

# or the expect-driver that boots, feeds the console script and checks the result:
PYTHONPATH=~/litex/litex ~/lutos-env/bin/python -m hw.soc.drive_litex_sim
```

The console script (`hw/soc/litex_sim_demo.txt`) sets up a tiny hand-checkable
model — 2 inputs, one layer of 2 neurons (neuron0 = AND, neuron1 = OR), 2
classes — with input `[1, 0]`, so out0 = AND(1,0) = 0, out1 = OR(0,1) = 1, and
the predicted class is 1.

## Generated CSR map (build/sim/csr.csv)

```
csr_base,lutx,0xf0001000
lutx_start,0xf0001000,rw     lutx_model_desc,0xf0001004,rw
lutx_in_addr,0xf0001008,rw   lutx_out_addr,0xf000100c,rw
lutx_busy,0xf0001010,ro      lutx_done,0xf0001014,ro
```

## Captured run (BIOS console in litex_sim)

```
litex> mem_write 0x40000000 0x1      ... (descriptor + conn + truth tables + input)
litex> mem_write 0xf0001004 0x40000000   # LUTX.model_desc
litex> mem_write 0xf0001008 0x40000300   # LUTX.in_addr
litex> mem_write 0xf000100c 0x40000400   # LUTX.out_addr
litex> mem_write 0xf0001000 0x1          # LUTX.start
litex> mem_read 0xf0001014
0xf0001014  01 00 00 00                   # done = 1  (LUTX finished)
litex> mem_read 0x40000400
0x40000400  01 00 00 00                   # prediction = class 1  ✓
```

LUTX DMA'd the model from DRAM, ran the layer sequencer + class head, and wrote
the prediction back to DRAM — the full CSR + DMA path exercised by a real CPU in
simulation. (The thorough bit-exact-vs-golden verification of this same path,
over real MNIST images, is `hw/lutx/tests/test_infer_top.py`.)
```
