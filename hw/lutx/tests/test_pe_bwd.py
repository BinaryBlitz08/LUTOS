from ._runner import run


def test_pe_bwd():
    run(toplevel="lutx_pe_bwd", test_module="dut_pe_bwd",
        sources=["sigmoid_rom.v", "lutx_pe_bwd.v"], mem_files=["sigmoid_rom.mem"])
