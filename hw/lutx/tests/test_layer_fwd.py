from ._runner import run


def test_layer_fwd():
    run(toplevel="lutx_layer_fwd", test_module="dut_layer_fwd",
        sources=["sigmoid_rom.v", "lutx_pe_fwd.v", "lutx_layer_fwd.v"],
        mem_files=["sigmoid_rom.mem"])
