from ._runner import run


def test_train_top():
    run(toplevel="lutx_train_top", test_module="dut_train_top",
        sources=["sigmoid_rom.v", "lutx_pe_bwd.v", "lutx_layer_bwd.v",
                 "lutx_update.v", "lutx_train_top.v"],
        mem_files=["sigmoid_rom.mem"])
