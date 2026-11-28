# Renode functional emulation (L2)

Runs the **real LUTOS kernel binary** on an emulated VexRiscv, with LUTX as a
peripheral backed by the Phase-1 golden model. Fast enough for kernel and
scheduling experiments at full model size.

## Status

- ✅ **Server** (`lutx_server.py`) — CPython, wraps the proven `LutxEngine`.
  `python -m sim.renode.lutx_server --selftest` passes (region-snapshot contract
  reproduces a direct emulator run).
- 🚧 **Peripheral + platform** (`lutx_peripheral.py`, `lutos.repl`, `run_lutos.resc`)
  — reference implementation; the platform `.repl` is generated from a SoC build
  (Phase 3/4), so end-to-end runs land with the kernel.
- ✅ **Renode installed** — v1.17.0 (osx-arm64 portable) at `~/Applications/Renode.app`,
  on PATH as `renode`. Verified headless: `renode --disable-xwt --version`.

The pure-Python functional emulator in `sim/emu` needs none of this and is the
primary L2 vehicle today (`python -m hw.tests.test_emu_engine`).

## Why a CPython server

Renode's embedded Python is IronPython and can't import NumPy, so the golden-model
math stays in CPython. The Renode peripheral snapshots the DRAM regions a job
touches (found from the descriptor header) and ships them to the server; the
server runs `LutxEngine` and returns the dirtied regions to write back.

## Flow (once Renode is installed)

```bash
# 1. build the SoC to get a Renode platform + kernel-facing csr.h/csr.json
~/lutos-env/bin/python -m hw.soc.lutos_soc --build
litex_json2renode build/sim/csr.json --auto-align auto > sim/renode/lutos.repl

# 2. start the CPython LUTX server
python -m sim.renode.lutx_server            # listens on 127.0.0.1:5577

# 3. run the kernel in Renode
renode sim/renode/run_lutos.resc
```
