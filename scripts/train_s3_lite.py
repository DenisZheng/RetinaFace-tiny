"""复现 RetinaFace-tiny S3-Lite (S4=48) 分阶段训练：R0 (CE+HNM, 250 轮) → R1 (QFL+HNM, 50 轮，主选) [→ R2 (QFL+no-HNM, 50 轮，备选)]。"""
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
from config import S3_DP_LITE

PARENT = {'r0': None, 'r1': 'r0', 'r2': 'r1'}
BEST = f'{S3_DP_LITE}_best.pth'
ARCHIVE = {
    'r0': 'f421ebb9e5a20075ed07880e81f756db34afa1c8a8a0b67c25c221314e2bd9a8',
    'r1': '1948563dcb02c0f976cd09171284e9ad3d15c5acad32f943e623960fcce4f504',
    'r2': '11c0216c065edcef019a5cf8ced4ad61fd208e557a8e790752948013e012adea',
}
LABELS = {
    'train': '9845b2a68e42dc015de6045d752f5337419c82c890fc92500e9e6390081515e6',
    'val': '4d42a89243b0f03135dcfbded8a1f81022ab919377b1a88011d6bdce13077c00',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_sources() -> dict[str, str]:
    files = [ROOT / 'train.py', ROOT / 'config.py', Path(__file__).resolve()]
    for directory in ('layers', 'models', 'utils'):
        files.extend(sorted((ROOT / directory).rglob('*.py')))
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for path in files
    }


def recipe(stage: str, data: Path, dest: Path, parent: Path | None = None, resume: bool = False) -> list[str]:
    if (parent is None) != (PARENT[stage] is None):
        raise ValueError('R0 必须从头训练；R1、R2 必须绑定上一阶段的最佳 EMA 权重')
    is_r0 = stage == 'r0'
    flags = [
        '--network', S3_DP_LITE,
        '--train-data', str(data / 'train'),
        '--val-data', str(data / 'val'),
        '--save-dir', str(dest),
        '--batch-size', '32',
        '--num-workers', '8',
        '--lr-schedule', 'linear',
        '--momentum', '0.9',
        '--weight-decay', '5e-4',
        '--assigner', 'fixed',
        '--bbox-loss', 'smooth_l1',
        '--epochs', '250' if is_r0 else '50',
        '--warmup-epochs', '5' if is_r0 else '1',
        '--learning-rate', '0.01' if is_r0 else '0.0005',
        '--min-learning-rate', '0.0001' if is_r0 else '0.00001',
        '--cls-loss', 'ce' if is_r0 else 'qfl',
        '--qfl-beta', '2',
    ]
    if stage == 'r2':
        flags.append('--no-hnm')
    if resume:
        flags.append('--resume')
    elif parent is not None:
        flags.extend(['--init-weights', str(parent)])
    return flags


def resolve_parent(stage: str, runs: Path, archived_parent: Path | None) -> tuple[Path | None, str | None]:
    previous = PARENT[stage]
    if previous is None:
        if archived_parent is not None:
            raise ValueError('R0 不接受热启动权重')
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


def completion_record(stage: str, parent_sha: str | None, best_path: Path, best_ap50: float | None = None) -> tuple[str, dict]:
    best_sha = sha(best_path)
    record = {
        'stage': stage,
        'network': S3_DP_LITE,
        'parent_sha256': parent_sha,
        'best_sha256': best_sha,
        'matches_archive': best_sha == ARCHIVE[stage],
    }
    if best_ap50 is not None:
        record['best_wider_val_128x96_ap50_percent'] = float(best_ap50) * 100.0
    return best_sha, record


def write_new(path: Path, record: dict) -> None:
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(PARENT), required=True, help='r0=250轮CE+HNM；r1=50轮QFL+HNM(主选)；r2=50轮QFL+no-HNM(备选)')
    parser.add_argument('--data-root', type=Path, required=True, help='含 train、val 两个子目录的 WIDER 根目录')
    parser.add_argument('--runs', type=Path, required=True, help='本轮训练使用的独立输出根目录')
    parser.add_argument('--archived-parent', type=Path, help='仅从指定的归档父权重开始，严格校验其 SHA-256')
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
    record = {
        'stage': stage,
        'network': S3_DP_LITE,
        'parent': PARENT[stage],
        'parent_sha256': parent_sha,
        'labels': labels,
        'argv': initial,
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'source_sha256': training_sources(),
    }
    manifest = dest / 'recipe.json'
    completed = dest / 'completed.json'
    if args.resume:
        if completed.exists() or not (dest / f'{S3_DP_LITE}_checkpoint.ckpt').is_file():
            raise ValueError('只能恢复已中断且有 checkpoint 的阶段')
        if json.loads(manifest.read_text(encoding='utf-8')) != record:
            raise ValueError('恢复时的数据、环境、训练参数或上游权重发生变化')
    elif dest.exists():
        raise FileExistsError(f'保留已有目录：{dest}，请换 --runs 或核对后使用 --resume')

    flags = recipe(stage, args.data_root, dest, parent, resume=args.resume)
    params = train.parse_args(flags)
    print(f'S3_LITE_RECIPE stage={stage} parent_sha256={parent_sha} argv={json.dumps(flags)}', flush=True)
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
    checkpoint = torch.load(dest / f'{S3_DP_LITE}_checkpoint.ckpt', map_location='cpu', weights_only=True)
    best_sha, completion = completion_record(stage, parent_sha, dest / BEST, checkpoint.get('best_ap50'))
    write_new(completed, completion)
    print(f'S3_LITE_STAGE_DONE stage={stage} best_sha256={best_sha} completion={json.dumps(completion)}')


if __name__ == '__main__':
    main()
