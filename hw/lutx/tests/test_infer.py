from ._runner import run


def test_infer():
    run(toplevel="lutx_pe_infer", test_module="dut_infer",
        sources=["lutx_pe_infer.v"])
