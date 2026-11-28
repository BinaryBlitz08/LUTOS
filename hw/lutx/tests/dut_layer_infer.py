"""cocotb integration test: the single-layer inference engine, chained across
layers (as the kernel/DMA will), reproduces golden binary inference bit-for-bit
-- every neuron's output bit, every layer -- and the cycle count = N neurons."""

import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "."))

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np

from model.config import NetConfig
from model.data import load_mnist
from model.golden.golden_net import GoldenLUTNet

CFG = NetConfig(name="rtl_infer", num_inputs=196, layers=(128, 128, 60),
                num_classes=10, wiring_seed=13)


async def _load(dut, bank, addr, data):
    dut.load_en.value = 1
    dut.load_bank.value = bank
    dut.load_addr.value = addr
    dut.load_data.value = int(data) & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.load_en.value = 0


async def _run_layer(dut, idx_a, idx_b, tt, in_bits):
    n = len(idx_a)
    dut.rst.value = 1                                    # clear FSM (BRAMs persist)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    for k in range(n):                                   # connectivity
        await _load(dut, 0, k, (int(idx_a[k]) << 16) | int(idx_b[k]))
    for k in range(n):                                   # truth tables (4-bit)
        packed = int(tt[k][0]) | (int(tt[k][1]) << 1) | \
                 (int(tt[k][2]) << 2) | (int(tt[k][3]) << 3)
        await _load(dut, 1, k, packed)
    for k in range(len(in_bits)):                        # input activations
        await _load(dut, 2, k, int(in_bits[k]))
    dut.num_neurons.value = n
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    while not int(dut.done.value):
        await RisingEdge(dut.clk)
    out = np.zeros(n, dtype=np.uint8)
    for k in range(n):
        dut.rd_addr.value = k
        await Timer(1, units="ns")
        out[k] = int(dut.rd_data.value)
    return out, int(dut.cycles.value)


@cocotb.test()
async def layer_infer_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.load_en.value = 0; dut.start.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0

    net = GoldenLUTNet(CFG, seed=1)
    d = load_mnist(scaled=True)
    tts = net.truth_tables()

    for img in range(3):
        bits = d["x_test"][img].astype(np.uint8)
        for li, (idx_a, idx_b) in enumerate(net.wiring):
            out, cyc = await _run_layer(dut, idx_a, idx_b, tts[li], bits)
            # golden expected bits for this layer
            a = bits[idx_a].astype(np.int64)
            b = bits[idx_b].astype(np.int64)
            sel = (a << 1) | b
            exp = np.take_along_axis(tts[li], sel[:, None], axis=1)[:, 0]
            assert np.array_equal(out, exp), \
                f"img{img} layer{li}: {int((out!=exp).sum())} bit mismatches"
            assert cyc == CFG.layers[li], f"cycle count {cyc} != {CFG.layers[li]}"
            bits = exp
        # end-to-end prediction matches golden forward_discrete
        pred = bits.reshape(CFG.num_classes, CFG.group_size).sum(1).argmax()
        gold = int(net.forward_discrete(d["x_test"][img:img+1])[0])
        assert int(pred) == gold, f"img{img}: pred {pred} != golden {gold}"
    dut._log.info("layer_infer: 3 images x 3 layers bit-exact vs golden; "
                  "cycles == N per layer")
