from __future__ import annotations

from microdefect_ai.gd32_ops import forbidden_ops, unsupported_ops


def test_supported_ops_pass() -> None:
    ops = {"Conv", "DepthConv", "Relu", "Resize", "Softmax"}
    assert unsupported_ops(ops) == set()
    assert forbidden_ops(ops) == set()


def test_nms_is_forbidden_in_model_graph() -> None:
    ops = {"Conv", "NonMaxSuppression"}
    assert forbidden_ops(ops) == {"NonMaxSuppression"}
    assert unsupported_ops(ops) == {"NonMaxSuppression"}
