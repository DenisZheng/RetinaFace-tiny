"""复现 B3-B：固定顺序 MSE-256 → 原生图复载 → batch=8 TQT，纯 ESP32-S3 W8A8。"""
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

from scripts.quantize_espdl import preprocess_camera_bgr, _collect_input_scale, _collect_output_scales
from utils.espdl import audit_onnx_graph

MANIFEST = ROOT / 'reports/b2_business_20261207/calibration.json'
PACK_SHA = '89b68f19f6a579ed3f3dc7bfc439c869aae0124f7d51584958f889be014a9a0c'
ONNX_SHA = '1bd3bc4b44077334897d96d7ba1f45a7101aa8788dcbae585c48d71c773f856c'
MSE_SHA = '7da4f1ebfb368ef27af8aaa1929ab26f9229e869f5440b870f1a2ef1f76ea8d5'
ESPDL_SHA = '592f2cd7fdade9efbbddb931d054489efbfe020c22c04cdf83b2896d4fb6ac4f'
SEED = 20261211


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def calibration(images):
    # 旧 KL 记录的 used 只标了前 32 张；B3-B 按清单原序使用全部 256 张。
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
        x = preprocess_camera_bgr(bgr, simulate_rgb565=True)
        if sha(x.tobytes()) != row['bgr_nchw_float32_sha256']:
            raise ValueError(f'校准张量不符：{i} {path}')
        data.append(x)
    pack = np.stack(data)
    if sha(pack.tobytes()) != PACK_SHA:
        raise ValueError('校准张量顺序或内容不符')
    return TensorDataset(torch.from_numpy(pack))


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


def restore_variable_order(graph):
    # ESP-PPQ 1.3.11 从 set 构建变量表，连 Clip、Resize 共享常量拆分后的编号也随进程变化。
    order = json.loads(Path(__file__).with_name('b3b_variable_order.json').read_text(encoding='utf-8'))
    variables = graph.variables
    if len(order) != len(variables) or set(order) != variables.keys():
        raise ValueError('图变量名与 B3-B 不一致，不能应用归档序列化顺序')
    constants = [op.inputs[index] for kind, index in (('Clip', 2), ('Resize', 2), ('Clip', 1))
                 for op in graph.operations.values() if op.type == kind]
    names = [f'PPQ_Variable_{i}' for i in range(70)]
    if (len(constants) != len(names) or {v.name for v in constants} != set(names)
            or not all(v.is_parameter and len(v.dest_ops) == 1 and v.source_op is None for v in constants)):
        raise ValueError('Clip 或 Resize 常量关系变化')
    for name in names:
        variables.pop(name)
    for name, var in zip(names, constants, strict=True):
        # 此版本的 name 只读；保留对象、连接和张量，仅在移出索引后重命名。
        var._name = name
        variables[name] = var
    for name in order:
        variables[name] = variables.pop(name)


def audit(graph):
    from esp_ppq.core import QuantizationProperty as Q, TargetPlatform

    biases = aligned = checked = 0
    for op in graph.operations.values():
        if op.platform != TargetPlatform.ESPDL_S3_INT8:
            raise ValueError(f'算子不在 ESPDL_S3_INT8：{op.name}')
        for i, (config, var) in enumerate(op.config_with_variable):
            q = config.dominated_by
            if q.scale is None:
                continue
            bias = op.type == 'Conv' and i == 2 and var.is_parameter
            exponent = torch.log2(q.scale.detach())
            if (q.num_of_bits != (20 if bias else 8) or torch.count_nonzero(q.offset).item()
                    or not all(q.policy.has_property(p) for p in (Q.PER_TENSOR, Q.SYMMETRICAL, Q.POWER_OF_2))
                    or not torch.isfinite(exponent).all() or not torch.equal(exponent, exponent.round())):
                raise ValueError(f'位宽、零点或刻度不符：{op.name} #{i}')
            checked += 1
            biases += int(bias)
        if op.type in ('Add', 'Concat'):
            configs = op.config.input_quantization_config + op.config.output_quantization_config
            scales = [c.dominated_by.scale for c in configs]
            if not all(torch.equal(scales[0], s) for s in scales[1:]):
                raise ValueError(f'共享刻度不一致：{op.name}')
            aligned += 1
    if (len(graph.operations), checked, biases, aligned) != (145, 536, 80, 15):
        raise ValueError(f'量化图结构变化：{len(graph.operations)}, {checked}, {biases}, {aligned}')
    return {'configs': checked, 'bias20': biases, 'aligned': aligned,
            'input': _collect_input_scale(graph), 'outputs': _collect_output_scales(graph)}


def quantize(onnx, images, out, retrained=False):
    if out.exists():
        raise FileExistsError(f'请指定新的输出目录：{out}')
    original = onnx.read_bytes()
    digest = sha(original)
    if not retrained and digest != ONNX_SHA:
        raise ValueError('原始 B3-B ONNX SHA-256 不符；新训练或不同导出器请先严格对拍，再用 --retrained')
    audit_onnx_graph(onnx, 96, 128)
    if version('esp-ppq') != '1.3.11':
        raise ValueError('B3-B 要求 esp-ppq==1.3.11')
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx, export_ppq_graph, load_native_graph
    from esp_ppq.core import TargetPlatform
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.quantization.optim import PassiveParameterQuantizePass, TrainedQuantizationThresholdPass

    data = calibration(images)
    print(f'B3B_CALIB_OK images=256 sha256={PACK_SHA}', flush=True)
    out.mkdir(parents=True)
    # ESP-PPQ 直接覆盖传入的 ONNX，必须隔离已核验的原图。
    copy = out / 'source.onnx'
    copy.write_bytes(original)
    reset_seed()
    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = 'mse'
    setting.equalization = False
    baseline = out / 'baseline.espdl'
    graph = espdl_quantize_onnx(
        onnx_import_file=str(copy), espdl_export_file=str(baseline),
        calib_dataloader=DataLoader(data, batch_size=1, shuffle=False), calib_steps=256,
        input_shape=[1, 3, 96, 128], inputs=None, target='esp32s3', num_of_bits=8,
        collate_fn=lambda x: x[0], setting=setting, device='cpu', error_report=False,
        skip_export=True, export_test_values=False, verbose=0,
    )
    audit(graph)
    restore_variable_order(graph)
    export_ppq_graph(graph=graph, platform=TargetPlatform.ESPDL_S3_INT8, graph_save_to=str(baseline))
    baseline_sha = sha(baseline.read_bytes())
    if not retrained and baseline_sha != MSE_SHA:
        raise ValueError(f'MSE 基线与归档不一致，未运行 TQT：{baseline_sha}')
    native = out / 'baseline.native'
    export_ppq_graph(graph=graph, platform=TargetPlatform.NATIVE, graph_save_to=str(native))
    print(f'B3B_MSE_OK sha256={baseline_sha}', flush=True)

    # 与原实验分阶段运行一致：重新设置种子，只复载本次生成的原生图。
    reset_seed()
    graph = load_native_graph(str(native))
    setting = QuantizationSettingFactory.espdl_setting()
    tqt = setting.tqt_optimization_setting
    if (tqt.steps, tqt.lr, tqt.block_size, tqt.is_scale_trainable) != (500, 1e-5, 4, True):
        raise ValueError('TQT 默认参数已变化')
    tuner = TrainedQuantizationThresholdPass(**vars(tqt))
    tuner.optimize(graph=graph, dataloader=DataLoader(data, batch_size=8, shuffle=False),
                   executor=TorchExecutor(graph, device='cpu'), collate_fn=lambda x: x[0])
    passive = setting.quantize_parameter_setting
    PassiveParameterQuantizePass(clip_visiblity=passive.clip_visiblity,
                                 pad_visiblity=passive.pad_visiblity).optimize(graph=graph)
    output = out / 'model.espdl'
    export_ppq_graph(graph=graph, platform=TargetPlatform.ESPDL_S3_INT8, graph_save_to=str(output))
    checks = audit(graph)
    export_ppq_graph(graph=graph, platform=TargetPlatform.NATIVE, graph_save_to=str(out / 'model.native'))
    actual = sha(output.read_bytes())
    report = {
        'source_onnx_sha256': digest, 'simplified_onnx_sha256': sha(copy.read_bytes()),
        'calibration_sha256': PACK_SHA, 'calibration_steps': 256, 'algorithm': 'mse', 'equalization': False,
        'seed': SEED, 'cpu_threads': 2, 'tqt_batch': 8, 'tqt': vars(tqt), 'audit': checks,
        'versions': {k: version(k) for k in ('torch', 'onnx', 'onnxsim', 'numpy', 'esp-ppq', 'flatbuffers')},
        'baseline_sha256': baseline_sha, 'espdl_sha256': actual,
        'selected_espdl_sha256': ESPDL_SHA, 'identical_espdl': actual == ESPDL_SHA,
    }
    (out / 'reproduction.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not retrained and actual != ESPDL_SHA:
        raise ValueError(f'与选定 ESP-DL 文件不一致：{actual}，保留中间结果供排查')
    print(f'B3B_TQT_DONE sha256={actual} identical_espdl={actual == ESPDL_SHA}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True, help='WIDER val 的 images 根目录')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--retrained', action='store_true', help='允许新训练产物与归档指纹不同，仍执行校准和纯 W8A8 审计')
    args = parser.parse_args()
    quantize(args.onnx, args.images, args.out_dir, args.retrained)
