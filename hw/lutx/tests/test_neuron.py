from ._runner import run


def test_neuron():
    run(toplevel="lutx_neuron", test_module="dut_neuron",
        sources=["sigmoid_rom.v", "lutx_pe_bwd.v", "lutx_update.v",
                 "lutx_neuron.v"], mem_files=["sigmoid_rom.mem"])
