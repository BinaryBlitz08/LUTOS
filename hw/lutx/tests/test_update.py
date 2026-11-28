from ._runner import run


def test_update():
    run(toplevel="lutx_update", test_module="dut_update",
        sources=["lutx_update.v"])
