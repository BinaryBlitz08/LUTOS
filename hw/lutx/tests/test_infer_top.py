from ._runner import run


def test_infer_top():
    run(toplevel="lutx_infer_top", test_module="dut_infer_top",
        sources=["lutx_layer_infer.v", "lutx_infer_top.v"])
