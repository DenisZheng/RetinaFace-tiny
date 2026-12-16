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
    parser.add_argument('--opset', type=int, help='ONNX opset (experiment B: 18; existing networks: 16).')
    parser.add_argument('--output', type=Path, help='Output path; defaults to the weights filename with .onnx.')

    params = parser.parse_args()
    if (params.height is None) != (params.width is None) or (
        params.height is not None and min(params.height, params.width) <= 0
    ):
        parser.error('--height and --width must be positive and specified together')
    if params.network in ESPDL_NETWORKS:
        if params.dynamic or params.opset not in (None, ESPDL_OPSET):
            parser.error('ESP-DL networks use static nine-output export and opset 18')
        if params.height is not None and (params.height, params.width) not in ESPDL_INPUT_SIZES:
            parser.error('ESP-DL networks support (height, width) of (320, 320) or (96, 128)')
    return params


@torch.no_grad()
def onnx_export(params):
    cfg = get_config(params.network)
    espdl = params.network in ESPDL_NETWORKS
    default_size = cfg['image_size'] if espdl else 640
    if isinstance(default_size, (tuple, list)):
        default_h, default_w = int(default_size[0]), int(default_size[1])
    else:
        default_h = default_w = int(default_size)
    height = params.height or default_h
    width = params.width or (default_w if params.height is None else params.height)
    opset = params.opset or (ESPDL_OPSET if espdl else 16)
    outputs = ESPDL_OUTPUT_NAMES if espdl else ('loc', 'conf', 'landmarks')
    dynamic_axes = None
    if params.dynamic:
        dynamic_axes = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            **{name: {0: 'batch_size', 1: 'num_anchors'} for name in outputs},
        }

    model = RetinaFace(cfg={**cfg, 'pretrain': False}, export_espdl=espdl).eval()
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
