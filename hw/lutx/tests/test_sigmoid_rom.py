from ._runner import run


def test_sigmoid_rom():
    run(toplevel="sigmoid_rom", test_module="dut_sigmoid",
        sources=["sigmoid_rom.v"], mem_files=["sigmoid_rom.mem"])
