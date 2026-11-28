"""Build + run the LiteX simulator with the LUTX inference core attached.

Reuses litex_sim's full plumbing (sim platform, serial console, BIOS, Verilator
build/run) and injects LUTX by subclassing its SimSoC. LUTX appears as a CSR
peripheral plus a Wishbone bus master that DMAs from DRAM.

Run (note the PYTHONPATH fix for the litex namespace-package issue):
    PYTHONPATH=~/litex/litex ~/lutos-env/bin/python -m hw.soc.run_litex_sim \
        --with-sdram --sdram-init build/model.json ...
"""

from __future__ import annotations

import litex.tools.litex_sim as ls
from hw.soc.lutx_infer_core import add_lutx_infer
from hw.soc.lutx_train_core import add_lutx_train

_OrigSimSoC = ls.SimSoC


class LutosSimSoC(_OrigSimSoC):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        add_lutx_infer(self, name="lutx")       # inference peripheral
        add_lutx_train(self, name="lutxt")      # training peripheral


ls.SimSoC = LutosSimSoC   # litex_sim.main() will now build our SoC


def main():
    ls.main()


if __name__ == "__main__":
    main()
