from ._runner import run


def test_layer_infer():
    run(toplevel="lutx_layer_infer", test_module="dut_layer_infer",
        sources=["lutx_layer_infer.v"])
