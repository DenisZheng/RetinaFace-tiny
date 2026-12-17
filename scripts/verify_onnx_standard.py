"""验证标准三输出 RetinaFace ONNX 与同权重 PyTorch（支持 S3-Lite RGB 原像素与普通 BGR 减均值网络）。"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import NETWORKS, get_config
from layers import PriorBox
from models import RetinaFace
from utils.box_utils import decode, decode_landmarks, nms
from utils.transform import BGR_MEAN, preprocess_bgr, preprocess_rgb_raw


def _assert_close(label, actual, expected, atol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label}: non-finite tensor")
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol, err_msg=label)
    print(f"{label}: max_abs_err={np.max(np.abs(actual - expected)):.3e}")


def _decode(outputs, priors, variance, height, width):
    loc, conf, landmarks = outputs
    boxes = decode(torch.from_numpy(loc[0]), priors, variance)
    points = decode_landmarks(torch.from_numpy(landmarks[0]), priors, variance)
    return (
        (boxes * boxes.new_tensor([width, height] * 2)).numpy(),
        conf[0, :, 1],
        (points * points.new_tensor([width, height] * 5)).numpy(),
    )


def _nms_anchor_indices(boxes, scores, conf_threshold, nms_threshold):
    candidates = np.flatnonzero(scores > conf_threshold)
    if len(candidates) == 0:
        return np.zeros((0,), dtype=np.int64)
    rows = np.column_stack((boxes[candidates], scores[candidates])).astype(np.float32)
    return np.sort(candidates[nms(rows, nms_threshold)])


@torch.inference_mode()
def verify(weights: Path, onnx_path: Path, network: str, height: int, width: int,
           image: Path | None = None, atol: float = 1e-5, conf_threshold: float = 0.3,
           nms_threshold: float = 0.4, strict_nms: bool = False) -> None:
    if not 0 < atol <= 1e-4:
        raise ValueError("--atol must be in (0, 1e-4]")
    cfg = get_config(network)
    input_format = cfg.get("input_format", "bgr_mean")
    model = RetinaFace({**cfg, "pretrain": False}).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    priors = PriorBox(cfg, (height, width)).generate_anchors()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"])
    onnx_input = session.get_inputs()
    onnx_outputs = session.get_outputs()
    if len(onnx_input) != 1 or onnx_input[0].shape != [1, 3, height, width]:
        raise ValueError(f"ONNX input contract mismatch: {[x.shape for x in onnx_input]}")
    if [x.name for x in onnx_outputs] != ["loc", "conf", "landmarks"]:
        raise ValueError(f"Expected standard outputs [loc, conf, landmarks], got {[x.name for x in onnx_outputs]}")

    inputs = [("random", np.random.default_rng(42).uniform(
        0.0, 255.0, (1, 3, height, width),
    ).astype(np.float32) if input_format == "rgb_raw" else np.random.default_rng(42).uniform(
        -123.0, 151.0, (1, 3, height, width),
    ).astype(np.float32))]
    if image is not None:
        raw = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f"Cannot read image: {image}")
        pixels = preprocess_rgb_raw(raw, height, width) if input_format == "rgb_raw" else preprocess_bgr(raw, height, width)
        inputs.append(("image", pixels[None]))

    for label, pixels in inputs:
        pt = tuple(t.numpy() for t in model(torch.from_numpy(pixels)))
        ort_out = tuple(session.run(["loc", "conf", "landmarks"], {"input": pixels}))
        for name, actual, expected in zip(("bbox", "conf", "landmarks"), ort_out, pt, strict=True):
            _assert_close(f"{label}/{name}", actual, expected, atol)
        pt_boxes, pt_scores, pt_points = _decode(pt, priors, cfg["variance"], height, width)
        ort_boxes, ort_scores, ort_points = _decode(ort_out, priors, cfg["variance"], height, width)
        _assert_close(f"{label}/decoded_bbox_px", ort_boxes, pt_boxes, max(atol * max(height, width), 1e-4))
        _assert_close(f"{label}/decoded_landmarks_px", ort_points, pt_points, max(atol * max(height, width), 1e-4))
        pt_keep = _nms_anchor_indices(pt_boxes, pt_scores, conf_threshold, nms_threshold)
        ort_keep = _nms_anchor_indices(ort_boxes, ort_scores, conf_threshold, nms_threshold)
        if strict_nms and not np.array_equal(pt_keep, ort_keep):
            raise AssertionError(f"{label}: PyTorch and ONNX NMS select different anchors")
        print(f"{label}/NMS: {'identical' if np.array_equal(pt_keep, ort_keep) else 'score-sensitive'} ({len(pt_keep)} vs {len(ort_keep)})")

    print(f"[ALL PASSED] standard 3-output ONNX matches PyTorch; network={network} HxW={height}x{width}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=NETWORKS, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--conf-threshold", type=float, default=0.3)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--strict-nms", action="store_true")
    args = parser.parse_args()
    verify(args.weights, args.onnx, args.network, args.height, args.width,
           args.image, args.atol, args.conf_threshold, args.nms_threshold, args.strict_nms)


if __name__ == "__main__":
    main()
