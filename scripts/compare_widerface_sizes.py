"""官方 biubug6 RetinaFace 与 S3-Lite R1 的 WIDER Face 同输入尺寸对照。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_OFFICIAL_PTH = WORKSPACE / "retinaface/retinaface_mobilenet0.25_Final.pth"
DEFAULT_OFFICIAL_ONNX = WORKSPACE / "retinaface/retinaface_mobilenet0.25_Final.onnx"
DEFAULT_S3_PTH = WORKSPACE.parent / "espressif/espdl_poc/experiments/retinaface_s3_lite/source/s3_dp_lite_r1_best.pth"
DEFAULT_IMAGES = WORKSPACE.parent / "espressif/espdl_poc/WIDER_val_for_scrfd/images"
DEFAULT_GT = WORKSPACE / "SCRFD-tiny/tools/widerface_evaluation/ground_truth"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "SCRFD-tiny/tools/widerface_evaluation"))
from official_retinaface import conv_macs, load_official_mobilenet025

sys.path.insert(0, str(ROOT))
from config import S3_DP_LITE, get_config
from layers import PriorBox
from models import RetinaFace
from utils.box_utils import decode
from utils.transform import letterbox_bgr, letterbox_rgb_raw


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def relative_path(path: Path) -> str:
    return Path(os.path.relpath(path.resolve(), WORKSPACE.resolve())).as_posix()


def list_wider_images(mat_path: Path) -> list[Path]:
    from scipy.io import loadmat

    mat = loadmat(str(mat_path))
    events = [event[0][0] for event in mat["event_list"]]
    files = mat["file_list"]
    paths = [Path(event) / f"{entry[0][0]}.jpg" for idx, event in enumerate(events) for entry in files[idx][0]]
    if len(paths) != 3226 or len(set(paths)) != len(paths):
        raise ValueError(f"WIDER validation list mismatch: {len(paths)}")
    return paths


def model_predict(model, config, raw_batch, priors, height, width, input_format, device):
    from torchvision.ops import nms as torchvision_nms

    pixels, meta = [], []
    for raw, rel in raw_batch:
        if input_format == "rgb_raw":
            tensor, scale, pad = letterbox_rgb_raw(raw, height, width, allow_upscale=False)
        else:
            tensor, scale, pad = letterbox_bgr(raw, height, width, allow_upscale=False)
        pixels.append(tensor)
        meta.append((raw.shape[0], raw.shape[1], scale, pad, rel))

    batch = torch.from_numpy(np.stack(pixels, axis=0)).to(device)
    with torch.inference_mode():
        locs, confs, _ = model(batch)
    results = []
    for idx, (image_h, image_w, scale, pad, rel) in enumerate(meta):
        boxes = decode(locs[idx], priors, config["variance"]) * locs.new_tensor([width, height, width, height])
        scores = confs[idx, :, 1]
        candidate = torch.where(scores > 0.02)[0]
        boxes, scores = boxes[candidate], scores[candidate]
        if scores.numel() > 5000:
            scores, top = scores.topk(5000, sorted=True)
            boxes = boxes[top]
        boxes = (boxes - boxes.new_tensor(pad * 2)) / boxes.new_tensor(scale * 2)
        boxes[:, 0::2].clamp_(0, image_w - 1)
        boxes[:, 1::2].clamp_(0, image_h - 1)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes, scores = boxes[valid], scores[valid]
        keep = torchvision_nms(boxes, scores, 0.4)
        keep = keep[torch.argsort(scores[keep], descending=True)[:750]]
        results.append((rel, boxes[keep].cpu().numpy(), scores[keep].cpu().numpy()))
    return results


def evaluate_one(model_name, model, config, input_format, height, width, images, images_root, gt_dir, device, batch_size):
    from evaluation import evaluation

    model = model.to(device).eval()
    priors = PriorBox(config, (height, width)).generate_anchors().to(device)
    with tempfile.TemporaryDirectory(prefix="retinaface_wider_") as tmp:
        pred_dir = Path(tmp) / "predictions"
        batch = []
        for index, rel in enumerate(images, start=1):
            image = cv2.imread(str(images_root / rel), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(images_root / rel)
            batch.append((image, rel))
            if len(batch) == batch_size or index == len(images):
                for name, boxes, scores in model_predict(
                    model, config, batch, priors, height, width, input_format, device,
                ):
                    output = pred_dir / name.with_suffix(".txt")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    order = np.argsort(-scores, kind="mergesort")
                    with output.open("w", encoding="utf-8", newline="\n") as stream:
                        stream.write(f"{name.as_posix()}\n{len(order)}\n")
                        for i in order:
                            x1, y1, x2, y2 = boxes[i]
                            stream.write(f"{x1:.4f} {y1:.4f} {x2-x1:.4f} {y2-y1:.4f} {scores[i]:.6f}\n")
                batch.clear()
                if index % 320 == 0 or index == len(images):
                    print(f"{model_name} {height}x{width}: {index}/{len(images)}", flush=True)
        easy, medium, hard = evaluation(str(pred_dir), str(gt_dir), return_aps=True, verbose=False)
    return {"easy": easy, "medium": medium, "hard": hard}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-pth", type=Path, default=DEFAULT_OFFICIAL_PTH)
    parser.add_argument("--official-onnx", type=Path, default=DEFAULT_OFFICIAL_ONNX)
    parser.add_argument("--s3-pth", type=Path, default=DEFAULT_S3_PTH)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sizes", nargs="+", choices=("128x96", "320x320"), default=("128x96", "320x320"))
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    # 先用发布 ONNX 核实官方 PTH 对应的原模型，误差按参考 ONNX 的浮点导出容差记录。
    official = load_official_mobilenet025(args.official_pth).to(device).eval()
    official_onnx = args.official_onnx
    if official_onnx.is_file():
        import onnxruntime as ort
        probe = np.random.default_rng(42).uniform(-123.0, 151.0, (1, 3, 640, 640)).astype(np.float32)
        session = ort.InferenceSession(str(official_onnx), providers=["CPUExecutionProvider"])
        if [item.shape for item in session.get_inputs()] != [[1, 3, 640, 640]]:
            raise ValueError("The released official ONNX must accept static [1,3,640,640] input")
        if len(session.get_outputs()) != 3 or [item.shape for item in session.get_outputs()] != [
            [1, 16800, 4], [1, 16800, 2], [1, 16800, 10],
        ]:
            raise ValueError("The released official ONNX must expose loc/conf/landmarks shapes for 640x640")
        with torch.inference_mode():
            pt = [x.cpu().numpy() for x in official(torch.from_numpy(probe).to(device))]
        ort_out = session.run(None, {session.get_inputs()[0].name: probe})
        if not all(np.isfinite(value).all() for value in (*pt, *ort_out)):
            raise ValueError("Official PTH/ONNX parity probe contains non-finite values")
        parity = [float(np.max(np.abs(a - b))) for a, b in zip(pt, ort_out, strict=True)]
        if max(parity) > 1e-4:
            raise AssertionError(f"Official PTH/ONNX parity exceeds 1e-4: {parity}")
    else:
        parity = None

    s3_config = {**get_config(S3_DP_LITE), "pretrain": False}
    s3_model = RetinaFace(s3_config).to(device).eval()
    s3_model.load_state_dict(torch.load(args.s3_pth, map_location="cpu", weights_only=True), strict=True)
    images = list_wider_images(args.ground_truth / "wider_face_val.mat")
    results = {}
    for size in args.sizes:
        height, width = (96, 128) if size == "128x96" else (320, 320)
        official_cfg = get_config("mobilenetv1_0.25")
        official_key = f"official_biubug6_mv1_025_{size}"
        results[official_key] = {
            "input_hw": [height, width],
            "preprocess": "BGR - [104,117,123], letterbox no-upscale",
            "source_pth_sha256": sha_file(args.official_pth),
            "params": sum(p.numel() for p in official.parameters()),
            "conv_macs": conv_macs(official, height, width, device=device),
            "wider_easy_medium_hard": evaluate_one(
                official_key, official, official_cfg, "bgr_mean", height, width,
                images, args.images, args.ground_truth, device, args.batch_size,
            ),
        }
        s3_key = f"s3_lite_r1_{size}"
        results[s3_key] = {
            "input_hw": [height, width],
            "preprocess": "RGB raw 0..255, black letterbox, no-upscale",
            "source_pth_sha256": sha_file(args.s3_pth),
            "params": sum(p.numel() for p in s3_model.parameters()),
            "conv_macs": conv_macs(s3_model, height, width, device=device),
            "wider_easy_medium_hard": evaluate_one(
                s3_key, s3_model, s3_config, "rgb_raw", height, width,
                images, args.images, args.ground_truth, device, args.batch_size,
            ),
        }

    report = {
        "metric": "Official WIDER FACE Easy/Medium/Hard AP, IoU=0.5, all 3226 validation images",
        "protocol": {
            "short_side_resize": "fixed tensor shape; resize to fit without upscaling, centered letterbox",
            "score_threshold": 0.02,
            "nms_iou": 0.4,
            "pre_nms_topk": 5000,
            "post_nms_topk": 750,
            "image_list_sha256": sha_bytes("\n".join(path.as_posix() for path in images).encode("utf-8")),
            "gt_sha256": {p.name: sha_file(p) for p in args.ground_truth.glob("*.mat")},
        },
        "official_weight": {"path": relative_path(args.official_pth), "sha256": sha_file(args.official_pth),
                             "onnx_path": relative_path(args.official_onnx) if args.official_onnx.is_file() else None,
                             "onnx_sha256": sha_file(args.official_onnx) if args.official_onnx.is_file() else None,
                             "onnx_parity_max_abs_640": parity},
        "s3_r1_weight": {"path": relative_path(args.s3_pth), "sha256": sha_file(args.s3_pth)},
        "images_root": relative_path(args.images),
        "ground_truth_root": relative_path(args.ground_truth),
        "runtime": {
            "python_torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "device": str(device),
        "batch_size": args.batch_size,
        "images": len(images),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"WIDER_SAME_SIZE_COMPARISON=PASS images={len(images)} results={len(results)} output={args.output}", flush=True)
    for name, record in results.items():
        aps = record["wider_easy_medium_hard"]
        print(f"{name}: Easy={aps['easy']*100:.2f}% Medium={aps['medium']*100:.2f}% Hard={aps['hard']*100:.2f}% MAC={record['conv_macs']/1e6:.3f}M")


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
