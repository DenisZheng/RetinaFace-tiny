import numpy as np


ESPDL_INPUT_SIZES = ((320, 320), (96, 128))  # (H, W)
ESPDL_OPSET = 18
STEPS = (8, 16, 32)
ESPDL_OUTPUT_NAMES = tuple(
    f"{head}_s{step}" for step in STEPS for head in ("cls", "bbox", "landm")
)


def restore_espdl_outputs(outputs):
    """九路 NCHW 输出按 stride、行列、Anchor 次序还原成普通 eval() 的三个张量。"""
    if len(outputs) != len(ESPDL_OUTPUT_NAMES):
        raise ValueError(f"Expected 9 outputs, got {len(outputs)}")

    heads = []
    for i, channels in enumerate((2, 4, 10)):
        head = [
            out.transpose(0, 2, 3, 1).reshape(out.shape[0], -1, channels)
            for out in outputs[i::3]
        ]
        heads.append(np.concatenate(head, axis=1))
    logits, boxes, landmarks = heads
    exp = np.exp(logits - logits.max(axis=2, keepdims=True))
    return boxes, exp / exp.sum(axis=2, keepdims=True), landmarks


def audit_onnx_graph(path, height, width):
    import onnx

    if (height, width) not in ESPDL_INPUT_SIZES:
        raise ValueError(f"Unsupported experiment B input (H,W): {(height, width)}")
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    if {opset.domain: opset.version for opset in model.opset_import}.get("") != ESPDL_OPSET:
        raise ValueError(f"Expected ONNX opset {ESPDL_OPSET}")

    def signature(info):
        tensor = info.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"Expected FP32 tensor: {info.name}")
        return info.name, tuple(dim.dim_value for dim in tensor.shape.dim)

    graph = model.graph
    if [signature(info) for info in graph.input] != [("input", (1, 3, height, width))]:
        raise ValueError(f"Expected static input [1, 3, {height}, {width}] named input")
    shapes = [(1, channels, height // step, width // step) for step in STEPS for channels in (4, 8, 20)]
    actual = [signature(info) for info in graph.output]
    if actual != list(zip(ESPDL_OUTPUT_NAMES, shapes)):
        raise ValueError(f"Unexpected ESP-DL output names, order or shapes: {actual}")

    forbidden = {"LeakyRelu", "Shape", "Gather", "NonZero", "Range", "Softmax", "Transpose", "Reshape"}
    unexpected = forbidden.intersection(node.op_type for node in graph.node)
    if unexpected:
        raise ValueError(f"Incompatible ONNX ops: {sorted(unexpected)}")
    if any(1280 in tensor.dims for tensor in graph.initializer):
        raise ValueError("A 1280-channel weight remains after the MobileNetV2 truncation")

    constants = {tensor.name: tensor for tensor in graph.initializer}
    resize_nodes = []
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = attr.t
        elif node.op_type == "Resize":
            resize_nodes.append(node)
    if len(resize_nodes) != 2:
        raise ValueError(f"Expected 2 FPN Resize nodes, got {len(resize_nodes)}")
    for node in resize_nodes:
        attrs = {attr.name: attr.s for attr in node.attribute}
        scales = constants.get(node.input[2]) if len(node.input) >= 3 else None
        if (scales is None or (len(node.input) >= 4 and node.input[3]) or
                attrs.get("mode", b"nearest") != b"nearest" or
                not np.array_equal(onnx.numpy_helper.to_array(scales), [1, 1, 2, 2])):
            raise ValueError(f"{node.name}: expected static 2x nearest Resize using scales=[1,1,2,2]")
    return model
