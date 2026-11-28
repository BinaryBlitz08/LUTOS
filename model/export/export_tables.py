"""Export a trained model to the artifacts the LUTX overlay and kernel consume.

Given trained parameters (from the L0 float net or the L1 golden model), this
produces:
  * truth_tables : per-layer (N,4) uint8, T_ij = 1 iff w_ij >= 0, column order
                   [00,01,10,11] indexed by (a<<1)|b -- exactly the 4 bits the
                   overlay bank stores per neuron.
  * descriptor   : JSON with topology, wiring seed, per-layer source indices,
                   class groups and temperature -- what model_create/model_commit
                   need to place a model in DRAM and flip it into service.

Also emits a packed bitstream of the truth tables (2 bits of the 4 are the two
"input-dependent" halves; here we pack all 4 bits/neuron LSB-first) for the
RAM-disk model image.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..config import CONFIGS, NetConfig
from ..wiring import build_wiring


def params_to_tables(w_list) -> list[np.ndarray]:
    """List of (N,4) float params -> list of (N,4) uint8 truth tables."""
    return [(np.asarray(w) >= 0).astype(np.uint8) for w in w_list]


def build_descriptor(cfg: NetConfig, version: int = 1) -> dict:
    wiring = build_wiring(cfg)
    return {
        "name": cfg.name,
        "version": version,
        "num_inputs": cfg.num_inputs,
        "layers": list(cfg.layers),
        "num_classes": cfg.num_classes,
        "group_size": cfg.group_size,
        "temperature": cfg.temperature,
        "wiring_seed": cfg.wiring_seed,
        "wiring": [{"idx_a": ia.tolist(), "idx_b": ib.tolist()}
                   for ia, ib in wiring],
    }


def pack_tables(tables) -> bytes:
    """Pack 4 bits/neuron LSB-first into bytes, layer by layer."""
    allbits = np.concatenate([t.reshape(-1) for t in tables]).astype(np.uint8)
    return np.packbits(allbits, bitorder="little").tobytes()


def export(cfg: NetConfig, w_list, out_dir: str, version: int = 1):
    os.makedirs(out_dir, exist_ok=True)
    tables = params_to_tables(w_list)
    desc = build_descriptor(cfg, version)

    np.savez(os.path.join(out_dir, "truth_tables.npz"),
             **{f"layer{i}": t for i, t in enumerate(tables)})
    with open(os.path.join(out_dir, "descriptor.json"), "w") as f:
        json.dump(desc, f, indent=2)
    with open(os.path.join(out_dir, "model.bin"), "wb") as f:
        f.write(pack_tables(tables))

    n_bits = sum(t.size for t in tables)
    print(f"exported {cfg.name} v{version} -> {out_dir}")
    print(f"  neurons={cfg.num_neurons}  truth-table bits={n_bits} "
          f"({n_bits/8:.0f} bytes packed)")
    return tables, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scaled", choices=list(CONFIGS))
    ap.add_argument("--params", required=True, help=".npz with w0,w1,... arrays")
    ap.add_argument("--out", default="eval/results/export")
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    data = np.load(args.params)
    w_list = [data[f"w{i}"] for i in range(len(cfg.layers))]
    export(cfg, w_list, args.out, args.version)


if __name__ == "__main__":
    main()
