import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.espdl import ESPDL_OUTPUT_NAMES, audit_onnx_graph
from utils.transform import BGR_MEAN


HEIGHT, WIDTH = 96, 128
CAMERA_HEIGHT, CAMERA_WIDTH = 240, 320
TARGET = "esp32s3"
CALIB_ALGORITHMS = ("mse", "minmax", "percentile", "kl")


def _rgb565_resize_128x96_bgr(canvas_bgr):
    """与 CoreS3 固件一致的 RGB565LE 打包、解包与 2.5x 定点双线性缩放，返回 BGR uint8。"""
    b, g, r = np.moveaxis(canvas_bgr.astype(np.uint16), 2, 0)
    raw = ((r >> 3 << 11) | (g >> 2 << 5) | (b >> 3)).astype(np.int32)
    r5, g6, b5 = raw >> 11, (raw >> 5) & 63, raw & 31
    pix = np.stack(((b5 << 3) | (b5 >> 2), (g6 << 2) | (g6 >> 4), (r5 << 3) | (r5 >> 2)), axis=-1)
    p = 10 * np.arange(WIDTH) + 3
    x, y = (p // 4)[None, :], (p[:HEIGHT] // 4)[:, None]
    ax, by = ((p % 4) * 512)[None, :, None], ((p[:HEIGHT] % 4) * 512)[:, None, None]
    h0 = pix[y, x] * (2048 - ax) + pix[y, x + 1] * ax
    h1 = pix[y + 1, x] * (2048 - ax) + pix[y + 1, x + 1] * ax
    out = (((2048 - by) * (h0 >> 4) >> 16) + (by * (h1 >> 4) >> 16) + 2) >> 2
    return out.astype(np.uint8)


def preprocess_camera_bgr(image, height=HEIGHT, width=WIDTH, simulate_rgb565=True):
    """4:3 等比居中补边至 320x240 后再缩至 128x96 并减 BGR 均值，避免非 4:3 图像拉伸形变。"""
    h, w = image.shape[:2]
    scale = min(CAMERA_WIDTH / w, CAMERA_HEIGHT / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (CAMERA_WIDTH - nw) // 2, (CAMERA_HEIGHT - nh) // 2
    canvas = np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), 128, dtype=np.uint8)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[y:y + nh, x:x + nw] = cv2.resize(image, (nw, nh), interpolation=interp)
    if simulate_rgb565 and (height, width) == (HEIGHT, WIDTH):
        resized = _rgb565_resize_128x96_bgr(canvas)
    else:
        resized = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_LINEAR)
    blob = resized.astype(np.float32) - np.asarray(BGR_MEAN, dtype=np.float32)
    return np.ascontiguousarray(blob.transpose(2, 0, 1))


class CalibDataset(Dataset):
    def __init__(self, root, max_images, simulate_rgb565=True):
        root = Path(root)
        images = sorted(
            path for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        self.paths = images[:max_images]
        self.simulate_rgb565 = simulate_rgb565

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read calibration image: {path}")
        return torch.from_numpy(preprocess_camera_bgr(image, HEIGHT, WIDTH, self.simulate_rgb565))


def _scale_exponent(scale):
    if isinstance(scale, list):
        return [int(round(math.log2(float(v)))) for v in scale]
    return int(round(math.log2(float(scale))))


def _collect_input_scale(graph):
    if "input" not in graph.inputs or not graph.inputs["input"].dest_ops:
        raise ValueError("No quantized input consumer found for graph input")
    first_op = graph.inputs["input"].dest_ops[0]
    config = first_op.config.input_quantization_config[0]
    master = config.dominated_by
    scale = master.scale.detach().cpu().tolist()
    return {
        "bits": master.num_of_bits,
        "scale": scale,
        "offset": master.offset.detach().cpu().tolist(),
        "exponent": _scale_exponent(scale),
    }


def _collect_output_scales(graph):
    if set(graph.outputs) != set(ESPDL_OUTPUT_NAMES):
        raise ValueError(f"Unexpected output names after quantization: {list(graph.outputs)}")
    result = {}
    for name in ESPDL_OUTPUT_NAMES:
        config = getattr(graph.outputs[name], "source_op_config", None)
        if config is None or config.scale is None or config.offset is None:
            raise ValueError(f"No quantization scale or offset available for {name}")
        master = config.dominated_by
        result[name] = {
            "bits": master.num_of_bits,
            "scale": master.scale.detach().cpu().tolist(),
            "offset": master.offset.detach().cpu().tolist(),
        }
    return result


def quantize(args):
    try:
        from esp_ppq import QuantizationSettingFactory
        from esp_ppq.api import espdl_quantize_onnx, get_target_platform
        from esp_ppq.quantization.analyse.layerwise import layerwise_error_analyse
    except ModuleNotFoundError as exc:
        if exc.name != "esp_ppq":
            raise
        raise RuntimeError("Run quantization in a separate ESP-PPQ environment") from exc

    model = audit_onnx_graph(args.onnx, HEIGHT, WIDTH)
    unknown_ops = set(args.int16_op) - {node.name for node in model.graph.node}
    if unknown_ops:
        raise ValueError(f"INT16 operator names not found in the verified ONNX: {sorted(unknown_ops)}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    dataset = CalibDataset(args.calib_dir, args.max_images, simulate_rgb565=not args.no_rgb565_sim)
    steps = min(args.calib_steps, len(dataset))
    if steps < 8:
        raise ValueError("Calibration requires at least 8 images/steps")
    # 输入固定 batch=1，校准和仿真保持相同布局。
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    def to_device(batch):
        return batch.to(args.device)

    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = args.calib_algorithm
    setting.equalization = args.equalization
    if args.tqt:
        if not hasattr(setting, "tqt_optimization_setting"):
            raise RuntimeError("The installed ESP-PPQ version does not expose TQT")
        setting.tqt_optimization = True
        setting.tqt_optimization_setting.collecting_device = args.device
    int16_platform = None
    if args.int16_op:
        int16_platform = get_target_platform(TARGET, num_of_bits=16)
        for name in args.int16_op:
            setting.dispatching_table.append(name, int16_platform)

    report_path = args.output.with_suffix(".layerwise.json")
    paths = (args.output, args.output.with_suffix(".json"), args.output.with_suffix(".info"), report_path)
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Output or report already exists for {args.output}; choose a new filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # ESP-PPQ 会将简化图写回导入路径，不能让它改动已核验的原图。
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        imported = Path(tmp) / args.onnx.name
        shutil.copyfile(args.onnx, imported)
        source_sha = hashlib.sha256(imported.read_bytes()).hexdigest()
        graph = espdl_quantize_onnx(
            onnx_import_file=str(imported),
            espdl_export_file=str(args.output),
            calib_dataloader=loader,
            calib_steps=steps,
            input_shape=[1, 3, HEIGHT, WIDTH],
            target=TARGET,
            num_of_bits=8,
            collate_fn=to_device,
            setting=setting,
            device=args.device,
            error_report=False,  # 显式收集并保存逐层结果，不重复执行内建分析。
            export_test_values=True,
            verbose=1,
        )
        imported_sha = hashlib.sha256(imported.read_bytes()).hexdigest()
    for name in args.int16_op:
        if name not in graph.operations or graph.operations[name].platform != int16_platform:
            raise ValueError(f"ESP-PPQ did not apply INT16 to {name}")
    input_scale = _collect_input_scale(graph)
    output_scales = _collect_output_scales(graph)
    errors = layerwise_error_analyse(
        graph=graph, dataloader=loader, collate_fn=to_device, running_device=args.device,
        steps=min(8, steps), verbose=False,
    )
    if not errors or not args.output.is_file():
        raise RuntimeError("ESP-PPQ did not generate a model and a non-empty layerwise report")
    report = {
        "target": TARGET,
        "source_onnx_sha256": source_sha,
        "imported_onnx_sha256": imported_sha,
        "calib_steps": steps,
        "calibration": args.calib_algorithm,
        "simulate_rgb565": not args.no_rgb565_sim,
        "equalization": args.equalization,
        "tqt": args.tqt,
        "tqt_setting": vars(setting.tqt_optimization_setting) if args.tqt else None,
        "int16_ops": args.int16_op,
        "input": input_scale,
        "outputs": output_scales,
        "output_exponents": {name: _scale_exponent(info["scale"]) for name, info in output_scales.items()},
        "layerwise_noise_to_signal": {name: float(error) for name, error in errors.items()},
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Quantized {args.output}; input exp={input_scale['exponent']}, output scales and layerwise errors: {report_path}")
    return graph


def build_parser():
    parser = argparse.ArgumentParser(description="Quantize 128x96 experiment B ONNX for ESP32-S3")
    parser.add_argument("--onnx", type=Path, required=True, help="Verified 128x96 nine-output ONNX")
    parser.add_argument("--calib-dir", type=Path, required=True, help="Separate calibration images; no business test data")
    parser.add_argument("--output", type=Path, required=True, help="New .espdl output path for this run")
    parser.add_argument("--max-images", type=int, default=256)
    parser.add_argument("--calib-steps", type=int, default=256)
    parser.add_argument("--calib-algorithm", choices=CALIB_ALGORITHMS, default="mse",
                        help="Activation calibration algorithm (default: mse to avoid KL input clipping and mid-layer bias)")
    parser.add_argument("--no-rgb565-sim", action="store_true",
                        help="Disable RGB565LE fixed-point resize simulation while keeping 4:3 aspect-preserving letterbox")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--equalization", action="store_true", help="Enable layerwise equalization (off by default)")
    parser.add_argument("--tqt", action="store_true", help="Evaluate TQT if supported by the installed ESP-PPQ")
    parser.add_argument("--int16-op", action="append", default=[], metavar="NAME",
                        help="Promote a confirmed sensitive operation to INT16; repeat for individual operations")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.output.suffix.lower() != ".espdl" or min(args.max_images, args.calib_steps) < 8:
        parser.error("An .espdl output path and at least 8 calibration images/steps are required")
    quantize(args)


if __name__ == "__main__":
    main()
