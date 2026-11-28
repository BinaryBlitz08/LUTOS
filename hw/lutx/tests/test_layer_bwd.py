from ._runner import run


def test_layer_bwd():
    run(toplevel="lutx_layer_bwd", test_module="dut_layer_bwd",
        sources=["sigmoid_rom.v", "lutx_pe_bwd.v", "lutx_layer_bwd.v"],
        mem_files=["sigmoid_rom.mem"])
