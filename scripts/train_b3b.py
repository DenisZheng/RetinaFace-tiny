"""复现 B2 → B3-A → B3-B，或单独运行 B3-B 参数的 350 轮随机初始化对照。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import train
from config import MOBILENET_V2_035

PARENT = {'b2': None, 'b3a': 'b2', 'b3b': 'b3a', 'b3b_scratch350': None}
BEST = f'{MOBILENET_V2_035}_best.pth'
SCRATCH_B3B_AP50 = 36.1124
ARCHIVE = {
    'b2': '24f5ca556f2abcbf1eefe1a0cf9f52aa4db6855c76413a8ba137cb4eed7f4e49',
    'b3a': '8e8cc7772ee80f33f570217aaf342cafa8375347febaae26d8138bbb1d84f958',
    'b3b': '402683fced218d77cf58cc7ba7a5aec9cb7ecbda55fe35b9f5f9027053e09156',
}
LABELS = {
    'train': '9845b2a68e42dc015de6045d752f5337419c82c890fc92500e9e6390081515e6',
    'val': '4d42a89243b0f03135dcfbded8a1f81022ab919377b1a88011d6bdce13077c00',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_sources():
    # Windows 检出时 Git 可能转换换行符，源码指纹统一按 LF 计算。
    files = [ROOT / 'train.py', ROOT / 'config.py', Path(__file__).resolve()]
    for directory in ('layers', 'models', 'utils'):
        files.extend(sorted((ROOT / directory).rglob('*.py')))
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for path in files}


def recipe(stage, data, dest, parent=None, resume=False):
    if (parent is None) != (PARENT[stage] is None):
        raise ValueError('B2 必须从头训练；B3-A、B3-B 必须绑定上一阶段的最佳权重')
    base = stage == 'b2'
    scratch_b3b = stage == 'b3b_scratch350'
    flags = [
        '--network', MOBILENET_V2_035, '--train-data', str(data / 'train'), '--val-data', str(data / 'val'),
        '--save-dir', str(dest), '--batch-size', '32', '--num-workers', '8', '--lr-schedule', 'linear',
        '--momentum', '0.9', '--weight-decay', '5e-4', '--assigner', 'fixed', '--bbox-loss', 'smooth_l1',
        '--epochs', '250' if base else '350' if scratch_b3b else '50',
        '--warmup-epochs', '5' if base else '1',
        '--learning-rate', '0.01' if base else '0.0005', '--min-learning-rate', '0.0001' if base else '0.00001',
        '--cls-loss', 'ce' if base else 'qfl', '--qfl-beta', '2',
    ]
    if stage in ('b3b', 'b3b_scratch350'):
        flags.append('--no-hnm')
    if resume:
        flags.append('--resume')
    elif parent is not None:
        flags.extend(['--init-weights', str(parent)])
    return flags


def resolve_parent(stage, runs, archived_parent):
    previous = PARENT[stage]
    if previous is None:
        if archived_parent is not None:
            raise ValueError('B2 不接受热启动权重')
        return None, None
    if archived_parent is not None:
        path = archived_parent
        expected = ARCHIVE[previous]
    else:
        path = runs / previous / BEST
        record = json.loads((path.parent / 'completed.json').read_text(encoding='utf-8'))
        if record['stage'] != previous:
            raise ValueError(f'上一阶段应为 {previous}')
        expected = record['best_sha256']
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'{stage} 需要 {previous} 的最佳 EMA 权重，实际 SHA-256={actual}')
    return path, actual


def completion_record(stage, parent_sha, best_path, best_ap50=None):
    best_sha = sha(best_path)
    completion = {'stage': stage, 'parent_sha256': parent_sha, 'best_sha256': best_sha}
    if stage in ARCHIVE:
        completion['matches_archive'] = best_sha == ARCHIVE[stage]
    else:
        if best_ap50 is None:
            raise ValueError('350 轮训练结束但没有内部验证 AP50')
        completion.update({
            'best_validation_ap50_percent': float(best_ap50) * 100,
            'b3b_reference_best_validation_ap50_percent': SCRATCH_B3B_AP50,
            'meets_b3b_internal_ap50_reference': float(best_ap50) * 100 >= SCRATCH_B3B_AP50,
            'b3b_reference_pth_sha256': ARCHIVE['b3b'],
        })
    return best_sha, completion


def write_new(path, record):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(PARENT), required=True,
                        help='b3b_scratch350 从随机初始化启用 QFL 和 no-HNM，共训练 350 轮')
    parser.add_argument('--data-root', type=Path, required=True, help='含 train、val 两个子目录的 WIDER 根目录')
    parser.add_argument('--runs', type=Path, required=True, help='本轮训练使用的独立输出根目录')
    parser.add_argument('--archived-parent', type=Path, help='仅从指定的历史最佳权重开始，严格校验其 SHA-256')
    parser.add_argument('--resume', action='store_true', help='从同一阶段的 checkpoint 恢复')
    parser.add_argument('--execute', action='store_true', help='通过预检后正式启动本阶段 GPU 训练')
    args = parser.parse_args(argv)
    stage = args.stage
    dest = args.runs / stage
    labels = {split: sha(args.data_root / split / 'label.txt') for split in LABELS}
    if labels != LABELS:
        raise ValueError(f'WIDER 标注与原实验不一致：{labels}')
    parent, parent_sha = resolve_parent(stage, args.runs, args.archived_parent)
    initial = recipe(stage, args.data_root, dest, parent)
    record = {'stage': stage, 'parent': PARENT[stage], 'parent_sha256': parent_sha,
              'labels': labels, 'argv': initial, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
              'source_sha256': training_sources()}
    manifest = dest / 'recipe.json'
    completed = dest / 'completed.json'
    if args.resume:
        if completed.exists() or not (dest / f'{MOBILENET_V2_035}_checkpoint.ckpt').is_file():
            raise ValueError('只能恢复已中断且有 checkpoint 的阶段')
        if json.loads(manifest.read_text(encoding='utf-8')) != record:
            raise ValueError('恢复时的数据、环境、训练参数或上游权重发生变化')
    elif dest.exists():
        raise FileExistsError(f'保留已有目录：{dest}，请换 --runs 或核对后使用 --resume')
    flags = recipe(stage, args.data_root, dest, parent, resume=args.resume)
    params = train.parse_args(flags)
    print(f'B3B_RECIPE stage={stage} parent_sha256={parent_sha} argv={json.dumps(flags)}', flush=True)
    if not args.execute:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('正式训练需要可用的 CUDA GPU')
    if torch.__version__.split('+')[0] != '2.4.1' or torch.version.cuda != '12.1':
        raise RuntimeError('请使用 Dockerfile.train 对应的 PyTorch 2.4.1 / CUDA 12.1 环境')
    for split in LABELS:
        if not (args.data_root / split / 'images').is_dir():
            raise FileNotFoundError(f'缺少 {split}/images')
    if not args.resume:
        dest.mkdir(parents=True)
        write_new(manifest, record)
    train.main(params)
    best_ap50 = None
    if stage == 'b3b_scratch350':
        checkpoint = torch.load(dest / f'{MOBILENET_V2_035}_checkpoint.ckpt', map_location='cpu', weights_only=True)
        best_ap50 = checkpoint['best_ap50']
    best_sha, completion = completion_record(stage, parent_sha, dest / BEST, best_ap50)
    write_new(completed, completion)
    event = 'B3B_SCRATCH350_DONE' if stage == 'b3b_scratch350' else 'B3B_STAGE_DONE'
    print(f'{event} best_sha256={best_sha} completion={json.dumps(completion)}')


if __name__ == '__main__':
    main()
