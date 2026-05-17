from __future__ import annotations

SUPPORTED_OPS = {
    "Add",
    "AveragePool",
    "Concat",
    "Concatenation",
    "Conv",
    "Conv2D",
    "DepthConv",
    "DepthwiseConv2dNative",
    "Div",
    "Expand_Dims",
    "FullyConnect",
    "Gather",
    "LeakyRelu",
    "Logistic",
    "MAXIMIN",
    "MaxPool",
    "Mean",
    "Mul",
    "Pad",
    "Quantize",
    "DeQuantize",
    "ReduceMax",
    "Relu",
    "Reshape",
    "Resize",
    "Softmax",
    "Split",
    "Sub",
    "Tanh",
    "Transpose",
    "UnidirectionalSequenceLSTM",
}

FORBIDDEN_EDGE_OPS = {
    "NonMaxSuppression",
    "NMS",
    "TopK",
}


def unsupported_ops(ops: set[str] | list[str]) -> set[str]:
    return {op for op in ops if op not in SUPPORTED_OPS}


def forbidden_ops(ops: set[str] | list[str]) -> set[str]:
    return {op for op in ops if op in FORBIDDEN_EDGE_OPS}
