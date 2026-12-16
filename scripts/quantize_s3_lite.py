"""复现 RetinaFace-tiny S3-Lite (S4=48) 纯 ESP32-S3 W8A8 量化：256 图 RGB 原像素 MSE-256 [→ batch=8 TQT]。"""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys

if __name__ == '__main__':
    os.environ.update(ENABLE_CUDA_KERNEL='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.quantize_espdl import _collect_input_scale, _collect_output_scales
from utils.espdl import audit_onnx_graph

MANIFEST = ROOT / 'reports/b2_business_20261207/calibration.json'
CALIB_PACK_SHA = 'c16d72d35259e9089c59ed67fe5937c2031182ebfd0c94a3b03774127255fe9e'
ARCHIVE_ONNX_SHA = {
    'tqt': '121ade5da8d3bc624453a6d1e217056a77e818445f083ac6e8ba7b569ca26595',
    'mse': 'b60f9d73dd635389e8618a8c1727e11932fa9281417a0ecf43503248f306df7f',
}
ARCHIVE_ESPDL_SHA = {
    'tqt': '619a8932fe4491a6c5ee92ae217927666e2d45886631e3973e533a881d86304f',
    'mse': '79d352520caa1807060a236df8c45991fc4ff219f39e7c82f0dcf057c94a5f00',
}
MSE_SEED = 20261215
TQT_SEED = 20261211


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def preprocess_rgb_raw_128x96(bgr: np.ndarray) -> np.ndarray:
    """S3-Lite 128×96 RGB 原像素前处理：双线性缩放到 128×96，转 RGB，不减均值、不除 255，输出 NCHW float32。"""
    resized = cv2.resize(bgr, (128, 96), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1), dtype=np.float32)


def calibration_rgb_256(images: Path) -> TensorDataset:
    rows = json.loads(MANIFEST.read_text(encoding='utf-8'))['items']
    if len(rows) != 256 or len({r['source_sha256'] for r in rows}) != 256:
        raise ValueError('校准清单必须含 256 张不同的 JPEG')
    data = []
    for i, row in enumerate(rows):
        path = (images / row['source']).resolve()
        if not path.is_relative_to(images.resolve()):
            raise ValueError(f'校准路径越界：{i}')
        source = path.read_bytes()
        if sha(source) != row['source_sha256']:
            raise ValueError(f'校准 JPEG 不符：{i} {path}')
        bgr = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'无法解码：{path}')
        data.append(preprocess_rgb_raw_128x96(bgr))
    pack = np.stack(data, axis=0)
    if sha(pack.tobytes()) != CALIB_PACK_SHA:
        raise ValueError('RGB 128×96 校准张量顺序或内容不符')
    return TensorDataset(torch.from_numpy(pack))


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def audit_s3_lite_w8a8(graph) -> dict:
    from esp_ppq.core import QuantizationProperty as Q, TargetPlatform

    biases = aligned = checked = 0
    for op in graph.operations.values():
        if op.platform != TargetPlatform.ESPDL_S3_INT8:
            raise ValueError(f'算子不在 ESPDL_S3_INT8：{op.name}')
        for i, (config, var) in enumerate(op.config_with_variable):
            q = config.dominated_by
            if q.scale is None:
                continue
            is_bias = op.type == 'Conv' and i == 2 and var.is_parameter
            exponent = torch.log2(q.scale.detach())
            if (
                q.num_of_bits != (20 if is_bias else 8)
                or torch.count_nonzero(q.offset).item()
                or not all(q.policy.has_property(p) for p in (Q.PER_TENSOR, Q.SYMMETRICAL, Q.POWER_OF_2))
                or not torch.isfinite(exponent).all()
                or not torch.equal(exponent, exponent.round())
            ):
                raise ValueError(f'纯 W8A8 位宽、零点或刻度不符：{op.name} #{i}')
            checked += 1
            biases += int(is_bias)
        if op.type in ('Add', 'Concat'):
            configs = op.config.input_quantization_config + op.config.output_quantization_config
            scales = [c.dominated_by.scale for c in configs]
            if not all(torch.equal(scales[0], s) for s in scales[1:]):
                raise ValueError(f'共享刻度不一致：{op.name}')
            aligned += 1
    if (len(graph.operations), checked, biases, aligned) != (70, 230, 44, 2):
        raise ValueError(f'S3-Lite 量化图结构变化：{(len(graph.operations), checked, biases, aligned)}')
    return {
        'ops': len(graph.operations),
        'configs': checked,
        'bias20': biases,
        'aligned': aligned,
        'input': _collect_input_scale(graph),
        'outputs': _collect_output_scales(graph),
    }


def quantize(onnx: Path, images: Path, out: Path, mode: str = 'tqt', retrained: bool = False) -> None:
    if out.exists():
        raise FileExistsError(f'请指定新的输出目录：{out}')
    original = onnx.read_bytes()
    digest = sha(original)
    if not retrained and digest != ARCHIVE_ONNX_SHA[mode]:
        raise ValueError(f'原始 S3-Lite ({mode}) ONNX SHA-256 不符；新训练或重导权重请先严格对拍，再加 --retrained')
    audit_onnx_graph(onnx, 96, 128)
    if version('esp-ppq') != '1.3.11':
        raise ValueError('S3-Lite 复现要求 esp-ppq==1.3.11')

    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx, export_ppq_graph, load_native_graph
    from esp_ppq.core import TargetPlatform
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.quantization.optim import PassiveParameterQuantizePass, TrainedQuantizationThresholdPass

    data = calibration_rgb_256(images)
    print(f'S3_LITE_CALIB_OK images=256 sha256={CALIB_PACK_SHA}', flush=True)
    out.mkdir(parents=True)
    # ESP-PPQ 简化阶段会改写传入的 ONNX，先复制隔离。
    copy = out / 'source.onnx'
    copy.write_bytes(original)

    reset_seed(MSE_SEED)
    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = 'mse'
    setting.equalization = False
    baseline = out / 'baseline_mse256.espdl'
    native = out / 'baseline_mse256.native'
    graph = espdl_quantize_onnx(
        onnx_import_file=str(copy),
        espdl_export_file=str(baseline),
        calib_dataloader=DataLoader(data, batch_size=1, shuffle=False),
        calib_steps=256,
        input_shape=[1, 3, 96, 128],
        inputs=None,
        target='esp32s3',
        num_of_bits=8,
        collate_fn=lambda x: x[0],
        setting=setting,
        device='cpu',
        error_report=False,
        skip_export=True,
        export_test_values=False,
        verbose=0,
    )
    checks = audit_s3_lite_w8a8(graph)
    export_ppq_graph(graph=graph, platform=TargetPlatform.ESPDL_S3_INT8, graph_save_to=str(baseline))
    export_ppq_graph(graph=graph, platform=TargetPlatform.NATIVE, graph_save_to=str(native))
    baseline_sha = sha(baseline.read_bytes())
    print(f'S3_LITE_MSE_OK sha256={baseline_sha}', flush=True)

    output = out / 'model.espdl'
    output_native = out / 'model.native'
    tqt_params = None
    if mode == 'tqt':
        reset_seed(TQT_SEED)
        tqt_graph = load_native_graph(str(native))
        tqt_setting = QuantizationSettingFactory.espdl_setting()
        tqt = tqt_setting.tqt_optimization_setting
        if (tqt.steps, tqt.lr, tqt.block_size, tqt.is_scale_trainable) != (500, 1e-5, 4, True):
            raise ValueError('TQT 默认参数已变化')
        tqt_params = vars(tqt)
        tuner = TrainedQuantizationThresholdPass(**tqt_params)
        tuner.optimize(
            graph=tqt_graph,
            dataloader=DataLoader(data, batch_size=8, shuffle=False),
            executor=TorchExecutor(tqt_graph, device='cpu'),
            collate_fn=lambda x: x[0],
        )
        passive = tqt_setting.quantize_parameter_setting
        PassiveParameterQuantizePass(
            clip_visiblity=passive.clip_visiblity,
            pad_visiblity=passive.pad_visiblity,
        ).optimize(graph=tqt_graph)
        checks = audit_s3_lite_w8a8(tqt_graph)
        export_ppq_graph(graph=tqt_graph, platform=TargetPlatform.ESPDL_S3_INT8, graph_save_to=str(output))
        export_ppq_graph(graph=tqt_graph, platform=TargetPlatform.NATIVE, graph_save_to=str(output_native))
    else:
        output.write_bytes(baseline.read_bytes())
        output_native.write_bytes(native.read_bytes())

    actual = sha(output.read_bytes())
    report = {
        'mode': mode,
        'source_onnx_sha256': digest,
        'simplified_onnx_sha256': sha(copy.read_bytes()),
        'calibration_sha256': CALIB_PACK_SHA,
        'calibration_steps': 256,
        'algorithm': 'mse',
        'equalization': False,
        'mse_seed': MSE_SEED,
        'tqt_seed': TQT_SEED if mode == 'tqt' else None,
        'cpu_threads': 2,
        'tqt_batch': 8 if mode == 'tqt' else None,
        'tqt': tqt_params,
        'audit': checks,
        'versions': {k: version(k) for k in ('torch', 'onnx', 'onnxsim', 'numpy', 'esp-ppq', 'flatbuffers')},
        'baseline_sha256': baseline_sha,
        'espdl_sha256': actual,
        'selected_espdl_sha256': ARCHIVE_ESPDL_SHA[mode],
        'identical_espdl_bytes': actual == ARCHIVE_ESPDL_SHA[mode],
    }
    (out / 'reproduction.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    print(f'S3_LITE_QUANT_DONE mode={mode} sha256={actual} identical_bytes={actual == ARCHIVE_ESPDL_SHA[mode]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True, help='128×96 RGB 静态九输出 ONNX 路径')
    parser.add_argument('--images', type=Path, required=True, help='WIDER val 的 images 根目录')
    parser.add_argument('--out-dir', type=Path, required=True, help='新输出目录（拒绝覆盖）')
    parser.add_argument('--mode', choices=('tqt', 'mse'), default='tqt', help='tqt=主选 R1 (MSE-256+batch=8 TQT)；mse=备选 R2 (仅MSE-256)')
    parser.add_argument('--retrained', action='store_true', help='允许新训练 ONNX 与归档哈希不同，仍强制校准和纯 W8A8 审计')
    args = parser.parse_args()
    quantize(args.onnx, args.images, args.out_dir, mode=args.mode, retrained=args.retrained)
