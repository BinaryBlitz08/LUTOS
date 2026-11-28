from ._runner import run


def test_pe_fwd():
    run(toplevel="lutx_pe_fwd", test_module="dut_pe_fwd",
        sources=["sigmoid_rom.v", "lutx_pe_fwd.v"], mem_files=["sigmoid_rom.mem"])
