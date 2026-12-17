import argparse
import inspect
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ESPDL_NETWORKS, NETWORKS, get_config
from models import RetinaFace
from utils.espdl import ESPDL_INPUT_SIZES, ESPDL_OPSET, ESPDL_OUTPUT_NAMES


def parse_arguments():
    parser = argparse.ArgumentParser(description='ONNX Export')

    parser.add_argument(
        '-w', '--weights',
        default='./weights/last.pth',
        type=str,
        help='Trained state_dict file path to open'
    )
    parser.add_argument(
        '-n', '--network',
        type=str,
        default='mobilenetv1',
        choices=NETWORKS,
        help='Backbone network architecture to use'
    )
    parser.add_argument(
        '--dynamic',
        action='store_true',
        help='Enable dynamic batch size and input dimensions for ONNX export'
    )

    parser.add_argument('--height', type=int, help='Fixed input height.')
    parser.add_argument('--width', type=int, help='Fixed input width.')
    parser.add_argument('--opset', type=int, help='ONNX opset (espdl/raw9: 18; standard: 16).')
    parser.add_argument(
        '--format',
        choices=('auto', 'espdl', 'raw9', 'standard'),
        default='auto',
        help='Export format: auto (espdl for ESP-DL nets, standard for others), espdl (strict 9-out), '
             'raw9 (arbitrary 32x-aligned 9-out for RKNN/NPU), or standard (3-out loc/conf/landmarks).',
    )
    parser.add_argument('--output', type=Path, help='Output path; defaults to the weights filename with .onnx.')

    params = parser.parse_args()
    if (params.height is None) != (params.width is None) or (
        params.height is not None and min(params.height, params.width) <= 0
    ):
        parser.error('--height and --width must be positive and specified together')
    fmt = _resolve_format(params)
    if fmt == 'espdl':
        if params.dynamic or params.opset not in (None, ESPDL_OPSET):
            parser.error('ESP-DL networks use static nine-output export and opset 18 (use --format standard or raw9 for generic NPU/ONNX export)')
        if params.height is not None and (params.height, params.width) not in ESPDL_INPUT_SIZES:
            parser.error('ESP-DL strict mode supports (height, width) of (320, 320) or (96, 128); use --format raw9 or standard for other sizes')
    elif fmt == 'raw9':
        if params.dynamic:
            parser.error('--format raw9 requires static input dimensions (no --dynamic)')
        if params.height is not None and (params.height % 32 != 0 or params.width % 32 != 0):
            parser.error('--format raw9 requires height and width divisible by 32')
    return params


def _resolve_format(params) -> str:
    fmt = getattr(params, 'format', 'auto') or 'auto'
    if fmt == 'auto':
        return 'espdl' if params.network in ESPDL_NETWORKS else 'standard'
    return fmt


@torch.no_grad()
def onnx_export(params):
    cfg = get_config(params.network)
    fmt = _resolve_format(params)
    raw_nine = fmt in ('espdl', 'raw9')
    default_size = cfg['image_size'] if params.network in ESPDL_NETWORKS else 640
    if isinstance(default_size, (tuple, list)):
        default_h, default_w = int(default_size[0]), int(default_size[1])
    else:
        default_h = default_w = int(default_size)
    height = params.height or default_h
    width = params.width or (default_w if params.height is None else params.height)
    if raw_nine and (height % 32 != 0 or width % 32 != 0):
        raise ValueError(f'Nine-output static export requires dimensions divisible by 32, got {height}x{width}')
    opset = params.opset or (ESPDL_OPSET if raw_nine else 16)
    outputs = ESPDL_OUTPUT_NAMES if raw_nine else ('loc', 'conf', 'landmarks')
    dynamic_axes = None
    if params.dynamic:
        dynamic_axes = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            **{name: {0: 'batch_size', 1: 'num_anchors'} for name in outputs},
        }

    model = RetinaFace(cfg={**cfg, 'pretrain': False}, export_espdl=raw_nine).eval()
    model.load_state_dict(torch.load(params.weights, map_location="cpu", weights_only=True))
    path = params.output or Path(Path(params.weights).stem + '.onnx')
    if path.resolve() == Path(params.weights).resolve():
        raise ValueError("ONNX output must not overwrite the input weights")
    path.parent.mkdir(parents=True, exist_ok=True)

    # PyTorch 2.4 没有 dynamo 参数；新版本显式选旧导出器，保持静态 Resize。
    exporter_options = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        exporter_options["dynamo"] = False
    torch.onnx.export(
        model, torch.zeros((1, 3, height, width)), str(path),
        input_names=['input'], output_names=list(outputs), dynamic_axes=dynamic_axes,
        opset_version=opset, do_constant_folding=True, **exporter_options,
    )
    print(f"Exported {path}: {height}x{width} HxW, {len(outputs)} outputs, opset {opset}")

if __name__ == '__main__':
    args = parse_arguments()
    onnx_export(args)
