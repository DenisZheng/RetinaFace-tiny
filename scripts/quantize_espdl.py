import argparse
import json
from pathlib import Path
import sys

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.espdl import ESPDL_OUTPUT_NAMES, audit_onnx_graph
from utils.transform import preprocess_bgr


HEIGHT, WIDTH = 96, 128
TARGET = "esp32s3"


class CalibDataset(Dataset):
    def __init__(self, root, max_images):
        images = sorted(
            path for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        self.paths = images[:max_images]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read calibration image: {path}")
        return torch.from_numpy(preprocess_bgr(image, HEIGHT, WIDTH))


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

    dataset = CalibDataset(args.calib_dir, args.max_images)
    steps = min(args.calib_steps, len(dataset))
    if steps < 8:
        raise ValueError("KL calibration requires at least 8 images/steps")
    # 输入固定 batch=1，校准和仿真保持相同布局。
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    def to_device(batch):
        return batch.to(args.device)

    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = "kl"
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
    graph = espdl_quantize_onnx(
        onnx_import_file=str(args.onnx),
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
    for name in args.int16_op:
        if name not in graph.operations or graph.operations[name].platform != int16_platform:
            raise ValueError(f"ESP-PPQ did not apply INT16 to {name}")
    output_scales = _collect_output_scales(graph)
    errors = layerwise_error_analyse(
        graph=graph, dataloader=loader, collate_fn=to_device, running_device=args.device,
        steps=min(8, steps), verbose=False,
    )
    if not errors or not args.output.is_file():
        raise RuntimeError("ESP-PPQ did not generate a model and a non-empty layerwise report")
    report = {
        "target": TARGET,
        "calib_steps": steps,
        "calibration": "kl",
        "equalization": args.equalization,
        "tqt": args.tqt,
        "int16_ops": args.int16_op,
        "outputs": output_scales,
        "layerwise_noise_to_signal": {name: float(error) for name, error in errors.items()},
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Quantized {args.output}; output scales and layerwise errors: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Quantize 128x96 experiment B ONNX for ESP32-S3")
    parser.add_argument("--onnx", type=Path, required=True, help="Verified 128x96 nine-output ONNX")
    parser.add_argument("--calib-dir", type=Path, required=True, help="Separate calibration images; no business test data")
    parser.add_argument("--output", type=Path, required=True, help="New .espdl output path for this run")
    parser.add_argument("--max-images", type=int, default=256)
    parser.add_argument("--calib-steps", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--equalization", action="store_true", help="Compare with the default KL-only baseline")
    parser.add_argument("--tqt", action="store_true", help="Evaluate TQT if supported by the installed ESP-PPQ")
    parser.add_argument("--int16-op", action="append", default=[], metavar="NAME",
                        help="Promote a confirmed sensitive operation to INT16; repeat for individual operations")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".espdl" or min(args.max_images, args.calib_steps) < 8:
        parser.error("An .espdl output path and at least 8 calibration images/steps are required")
    quantize(args)


if __name__ == "__main__":
    main()
