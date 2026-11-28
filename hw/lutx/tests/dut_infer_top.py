"""cocotb end-to-end test: LUTX runs a full multi-layer inference driven ONLY by
CSRs + a memory bus -- the way the CPU/kernel will.  A Python DRAM model serves
LUTX's master port; we pack a model + image into DRAM, pulse start, and read the
predicted class LUTX writes back -- compared to golden forward_discrete."""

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

CFG = NetConfig(name="e2e", num_inputs=196, layers=(128, 128, 60),
                num_classes=10, wiring_seed=29)
DESC = 0x1000
IN = 0x8000
OUT = 0x9000
DATA = 0x10000


def pack_model(net, mem):
    """Lay the descriptor + connectivity + truth tables into the DRAM dict."""
    cfg = net.cfg
    tts = net.truth_tables()
    mem[DESC + 0] = len(cfg.layers)
    mem[DESC + 4] = cfg.num_inputs
    mem[DESC + 8] = cfg.num_classes
    mem[DESC + 12] = cfg.group_size
    ptr = DATA
    for li, (ia, ib) in enumerate(net.wiring):
        n = cfg.layers[li]
        conn_addr = ptr
        for k in range(n):
            mem[conn_addr + k * 4] = ((int(ia[k]) & 0xFFFF) << 16) | (int(ib[k]) & 0xFFFF)
        ptr += n * 4
        tt_addr = ptr
        for k in range(n):
            t = tts[li][k]
            mem[tt_addr + k * 4] = int(t[0]) | (int(t[1]) << 1) | \
                (int(t[2]) << 2) | (int(t[3]) << 3)
        ptr += n * 4
        rec = DESC + 16 + li * 12
        mem[rec + 0] = n
        mem[rec + 4] = conn_addr
        mem[rec + 8] = tt_addr


async def dram_server(dut, mem):
    dut.mem_ack.value = 0
    acked = False
    while True:
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        if acked:
            dut.mem_ack.value = 0
            acked = False
            continue
        if int(dut.mem_stb.value) == 1:
            adr = int(dut.mem_adr.value)
            if int(dut.mem_we.value) == 1:
                mem[adr] = int(dut.mem_dat_w.value)
            else:
                dut.mem_dat_r.value = mem.get(adr, 0)
            dut.mem_ack.value = 1
            acked = True


@cocotb.test()
async def infer_top_end_to_end(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    mem = {}
    cocotb.start_soon(dram_server(dut, mem))

    net = GoldenLUTNet(CFG, seed=4)
    pack_model(net, mem)
    d = load_mnist(scaled=True)

    dut.start.value = 0
    for img in range(3):
        bits = d["x_test"][img].astype(np.uint8)
        for k in range(CFG.num_inputs):          # write the image into DRAM
            mem[IN + k * 4] = int(bits[k])
        mem[OUT] = 0xDEAD

        dut.rst.value = 1
        await RisingEdge(dut.clk)
        dut.rst.value = 0
        dut.model_desc.value = DESC
        dut.in_addr.value = IN
        dut.out_addr.value = OUT
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0

        for _ in range(200000):                   # wait for done (bounded)
            await RisingEdge(dut.clk)
            await Timer(1, units="ns")
            if int(dut.done.value):
                break
        else:
            assert False, f"img{img}: LUTX never asserted done"

        pred = mem[OUT]
        gold = int(net.forward_discrete(d["x_test"][img:img + 1])[0])
        assert pred == gold, f"img{img}: LUTX pred {pred} != golden {gold}"
        dut._log.info(f"img{img}: LUTX end-to-end pred={pred} == golden {gold}")
    dut._log.info("infer_top: 3 images classified end-to-end via CSR+DMA, "
                  "bit-exact vs golden")
