import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ESPDL_NETWORKS, MOBILENET_V2_035, get_config
from layers import PriorBox
from models import RetinaFace
from utils.box_utils import decode, decode_landmarks, nms
from utils.espdl import ESPDL_INPUT_SIZES, ESPDL_OUTPUT_NAMES, STEPS, audit_onnx_graph, restore_espdl_outputs
from utils.transform import preprocess_bgr, preprocess_rgb_raw


def _audit_raw9_onnx(onnx_path, height, width, network):
    if (height, width) in ESPDL_INPUT_SIZES:
        audit_onnx_graph(onnx_path, height, width)
        print(f"ESP-DL graph OK: network={network}, HxW={height}x{width}, nine ordered outputs")
        return

    import onnx

    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    opsets = {opset.domain: opset.version for opset in graph.opset_import}
    if opsets.get("") != 18:
        raise ValueError(f"Generic raw9 ONNX requires opset 18, got {opsets.get('')}")
    if len(graph.graph.input) != 1:
        raise ValueError("Generic raw9 ONNX must have one fixed input")
    input_info = graph.graph.input[0]
    shape = tuple(dim.dim_value for dim in input_info.type.tensor_type.shape.dim)
    if input_info.name != "input" or shape != (1, 3, height, width):
        raise ValueError(f"Expected static input [1,3,{height},{width}], got {input_info.name} {shape}")
    expected_shapes = [
        (1, channels, height // step, width // step)
        for step in STEPS for channels in (4, 8, 20)
    ]
    actual_names = [output.name for output in graph.graph.output]
    actual_shapes = [tuple(dim.dim_value for dim in output.type.tensor_type.shape.dim) for output in graph.graph.output]
    if actual_names != list(ESPDL_OUTPUT_NAMES) or actual_shapes != expected_shapes:
        raise ValueError(f"Unexpected generic raw9 output contract: {list(zip(actual_names, actual_shapes))}")
    print(f"Generic raw9 graph OK: network={network}, HxW={height}x{width}, nine ordered outputs")


def _compare(label, actual, expected, atol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label}: found non-finite values")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=label)
    print(f"{label}: max_abs_err={np.max(np.abs(actual - expected)):.3e}")


def _decode(outputs, priors, variance, height, width):
    loc, conf, landm = outputs
    boxes = decode(torch.from_numpy(loc[0]), priors, variance)
    landmarks = decode_landmarks(torch.from_numpy(landm[0]), priors, variance)
    return (
        (boxes * boxes.new_tensor([width, height] * 2)).numpy(),
        conf[0, :, 1],
        (landmarks * landmarks.new_tensor([width, height] * 5)).numpy(),
    )


def _after_nms(boxes, scores, conf_threshold, nms_threshold):
    candidates = np.flatnonzero(scores > conf_threshold)
    detections = np.column_stack((boxes[candidates], scores[candidates]))
    # 只比较是否保留同一个 Anchor；同分框的输出顺序不影响结果。
    return np.sort(candidates[nms(detections, nms_threshold)])


def _check_nms(label, pt_boxes, pt_scores, onnx_boxes, onnx_scores, conf_threshold, nms_threshold, strict):
    pt_kept = _after_nms(pt_boxes, pt_scores, conf_threshold, nms_threshold)
    onnx_kept = _after_nms(onnx_boxes, onnx_scores, conf_threshold, nms_threshold)
    if np.array_equal(onnx_kept, pt_kept):
        print(f"{label}/NMS: {len(pt_kept)} matching detections")
        return True
    if strict:
        raise AssertionError(f"{label}: NMS selected different anchors with the models' own scores")

    # NMS 的排序和置信度门限是离散决策。分别固定双方的分数重放，
    # 只有两次重放都证明框坐标不会改变选择，才把差异归因于分数精度。
    for boxes, scores, expected in ((onnx_boxes, pt_scores, pt_kept), (pt_boxes, onnx_scores, onnx_kept)):
        replayed = _after_nms(boxes, scores, conf_threshold, nms_threshold)
        np.testing.assert_array_equal(replayed, expected, err_msg=f"{label}: NMS differs even with shared scores")
    differing = len(np.setxor1d(pt_kept, onnx_kept))
    print(f"{label}/NMS: {differing} score-sensitive anchors; selections agree under either shared score order")
    return False


@torch.inference_mode()
def verify(
    weights, onnx_path, height, width, image=None, atol=1e-5,
    conf_threshold=0.3, nms_threshold=0.4, strict_nms=False, network=MOBILENET_V2_035,
):
    cfg = get_config(network)
    input_format = cfg.get("input_format", "bgr_mean")
    maximum_atol = 2e-5 if input_format == "rgb_raw" else 1e-5
    if not 0 < atol <= maximum_atol:
        raise ValueError(f"{input_format} ONNX comparison requires atol in (0, {maximum_atol:g}]")
    _audit_raw9_onnx(onnx_path, height, width, network)
    model = RetinaFace(cfg={**cfg, 'pretrain': False}).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    priors = PriorBox(cfg, (height, width)).generate_anchors()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])

    input_format = cfg.get("input_format", "bgr_mean")
    lo, hi = (0.0, 255.0) if input_format == "rgb_raw" else (-123.0, 151.0)
    random_input = np.random.default_rng(42).uniform(lo, hi, (1, 3, height, width)).astype(np.float32)
    inputs = [("random", random_input)]
    if image is not None:
        raw = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f"Cannot read validation image: {image}")
        if input_format == "rgb_raw":
            resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
            pixels = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)
            inputs.append(("image", pixels[None]))
        else:
            inputs.append(("image", preprocess_bgr(raw, height, width)[None]))

    native_nms_agrees = True
    for label, pixels in inputs:
        pt = tuple(t.numpy() for t in model(torch.from_numpy(pixels)))
        onnx = restore_espdl_outputs(session.run(list(ESPDL_OUTPUT_NAMES), {"input": pixels}))
        for name, actual, expected in zip(("bbox", "class_prob", "landmark"), onnx, pt):
            _compare(f"{label}/{name}", actual, expected, atol)

        pt_boxes, pt_scores, pt_points = _decode(pt, priors, cfg["variance"], height, width)
        onnx_boxes, onnx_scores, onnx_points = _decode(onnx, priors, cfg["variance"], height, width)
        _compare(f"{label}/decoded_bbox_px", onnx_boxes, pt_boxes, 1e-2)
        _compare(f"{label}/decoded_landmarks_px", onnx_points, pt_points, 1e-2)
        native_nms_agrees &= _check_nms(
            label, pt_boxes, pt_scores, onnx_boxes, onnx_scores, conf_threshold, nms_threshold, strict_nms,
        )

    status = "identical NMS choices" if native_nms_agrees else "NMS score sensitivity reported above"
    print(f"[ALL PASSED] ONNX structure, PyTorch outputs and decoded geometry agree; {status}")


def main():
    parser = argparse.ArgumentParser(description="Verify ESP-DL nine-output ONNX against PyTorch")
    parser.add_argument("--network", choices=ESPDL_NETWORKS, default=MOBILENET_V2_035)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--image", type=Path, help="Optional validation image; not a business-test image")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--conf-threshold", type=float, default=0.3)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--strict-nms", action="store_true",
                        help="Require identical native NMS decisions even near score ties or thresholds.")
    args = parser.parse_args()
    if not 0 <= args.conf_threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        parser.error("Thresholds must be between 0 and 1")
    verify(args.weights, args.onnx, args.height, args.width, args.image, args.atol,
           args.conf_threshold, args.nms_threshold, args.strict_nms, network=args.network)


if __name__ == "__main__":
    main()
