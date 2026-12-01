"""用未修改的实验 B 源码和旧权重复现 473 个错误负样本，再重放 B2 监督。"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import random
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MOBILENET_V2_035, get_config
from layers import MultiBoxLoss, PriorBox
from models import RetinaFace
from utils.box_utils import IGNORE_GT_COVERAGE, IGNORE_MAX_AREA_RATIO, IGNORE_MIN_LIMIT_PRIOR_RATIO, match, xywh2xyxy
from utils.dataset import WiderFaceDetection


SEED = 20261201
BATCH_SIZE = 32
SAMPLE_SIZE = 960


def _load_legacy(path):
    spec = spec_from_file_location(f'b1_{path.stem}', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay_crop(legacy, image, target, seed):
    """锁定旧裁剪与颜色，仅补回同一窗口内被 8px 门槛删除的标注。"""
    aug = legacy.Augmentation(320, legacy.BGR_MEAN, scale_min_face_size=True)
    original = legacy._crop
    kept_mask = None

    def restore(image, boxes, labels, landmarks, size, min_face_size, **options):
        nonlocal kept_mask
        crop, kept_boxes, _, _, pad = original(image, boxes, labels, landmarks, size, min_face_size, **options)
        if pad:
            kept_mask = np.ones(len(boxes), dtype=bool)
            return crop, boxes, labels, landmarks, pad
        offset = crop.ctypes.data - image.ctypes.data
        top, rest = divmod(offset, image.strides[0])
        left, rem = divmod(rest, image.strides[1])
        assert rem == 0
        h, w = crop.shape[:2]
        xy = np.array([left, top])
        end = xy + (w, h)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        selected = ((centers > xy) & (centers < end)).all(axis=1)
        visible = boxes[selected].copy()
        visible[:, :2] = np.maximum(visible[:, :2], xy)
        visible[:, 2:] = np.minimum(visible[:, 2:], end)
        visible -= np.tile(xy, 2)
        points = landmarks[selected].reshape(-1, 5, 2)
        points -= xy
        np.clip(points, 0, [w, h], out=points)
        points = points.reshape(-1, 10)
        wh = visible[:, 2:] - visible[:, :2]
        kept_mask = np.minimum(wh[:, 0] / w, wh[:, 1] / h) * size >= min_face_size
        np.testing.assert_array_equal(visible[kept_mask], kept_boxes)
        return crop, visible, labels[selected], points, pad

    random.seed(seed)
    np.random.seed(seed)
    old_pixels, old_targets = aug(image, target)
    random.seed(seed)
    np.random.seed(seed)
    with patch.object(legacy, '_crop', restore):
        pixels, restored = aug(image, target)
    np.testing.assert_array_equal(pixels, old_pixels)
    np.testing.assert_array_equal(restored[kept_mask], old_targets)
    return torch.from_numpy(pixels), torch.from_numpy(old_targets).float(), torch.from_numpy(restored).float(), ~kept_mask


def _match_targets(matcher, target, priors, variance, labels):
    n = len(priors)
    conf = torch.zeros((1, n), dtype=torch.long)
    info = matcher(0.35, target[:, :4], priors, variance, labels, target[:, 4:14],
                   torch.zeros((1, n, 4)), conf, torch.zeros((1, n, 10)), 0)
    return conf[0], info


def _background_gradient(criterion, logits, targets):
    cls = logits.detach().requires_grad_(True)
    n, a, _ = cls.shape
    loss = criterion((cls.new_zeros((n, a, 4)), cls, cls.new_zeros((n, a, 10))), targets)[1]
    return torch.autograd.grad(loss, cls)[0][:, :, 1] > 0


def replay(source, train_data, weights, device):
    legacy = _load_legacy(source / 'utils' / 'transform.py')
    legacy_match = _load_legacy(source / 'utils' / 'box_utils.py').match
    old_loss = _load_legacy(source / 'layers' / 'modules' / 'multibox_loss.py')
    old_loss.match = legacy_match
    cfg = get_config(MOBILENET_V2_035)
    dataset = WiderFaceDetection(train_data, skip_empty=True)
    indices = random.Random(SEED).sample(range(len(dataset)), SAMPLE_SIZE)
    priors = PriorBox(cfg, (320, 320)).generate_anchors()
    corners = xywh2xyxy(priors)
    prior_area = priors[:, 2:].prod(dim=1)
    min_area_limit = prior_area.min() * IGNORE_MIN_LIMIT_PRIOR_RATIO
    variance = cfg['variance']
    baseline = old_loss.MultiBoxLoss(priors, 0.35, 7, variance)
    b2 = MultiBoxLoss(priors, 0.35, 7, variance)
    model = RetinaFace(cfg).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    logits = []
    model.class_head.register_forward_hook(lambda model, args, out: logits.append(out.detach().cpu()))
    old_errors = new_errors = skipped_regions = removed_count = ignore_background_gradients = 0
    for start in range(0, SAMPLE_SIZE, BATCH_SIZE):
        images, old_targets, targets, was_dropped, must_ignore = [], [], [], [], []
        for index in indices[start:start + BATCH_SIZE]:
            image, raw = dataset[index]
            pixels, old, full, dropped = replay_crop(legacy, image.numpy(), raw, SEED + index)
            old_ids, _ = _match_targets(legacy_match, old, priors, variance, torch.arange(1, len(old) + 1))
            full_ids, _ = _match_targets(legacy_match, full, priors, variance, torch.arange(1, len(full) + 1))
            was_dropped.append((old_ids == 0) & (full_ids > 0) & torch.from_numpy(dropped)[(full_ids - 1).clamp_min(0)])

            conf, info = _match_targets(match, full, priors, variance, full[:, 14])
            hits = torch.bincount(info.gt_indices[conf > 0], minlength=len(full))
            gt = full[hits == 0, :4]
            area = (gt[:, 2:] - gt[:, :2]).prod(dim=1, keepdim=True)
            coverage = (torch.minimum(gt[:, None, 2:], corners[:, 2:]) -
                        torch.maximum(gt[:, None, :2], corners[:, :2])).clamp_min(0).prod(dim=2)
            max_area = torch.maximum(area * IGNORE_MAX_AREA_RATIO, min_area_limit)
            protected = ((area > 0) & (coverage >= area * IGNORE_GT_COVERAGE)
                         & (prior_area <= max_area)).any(dim=0) & (conf <= 0)
            actual_ignore = conf < 0
            if not torch.equal(actual_ignore, protected):
                missing = int((protected & ~actual_ignore).sum())
                extra = int((actual_ignore & ~protected).sum())
                raise ValueError(f'Image {index}: incorrect scale-aware Ignore mask; missing={missing}, extra={extra}')
            skipped_regions += int(protected.sum())
            removed_count += int(dropped.sum())
            must_ignore.append(actual_ignore)
            images.append(pixels)
            old_targets.append(old)
            targets.append(full)

        with torch.no_grad():
            model(torch.stack(images).to(device))
        pred = logits.pop()
        conflicts = torch.stack(was_dropped) & _background_gradient(baseline, pred, old_targets)
        b2_background = _background_gradient(b2, pred, targets)
        old_errors += int(conflicts.sum())
        new_errors += int((b2_background & conflicts).sum())
        ignore_background_gradients += int((b2_background & torch.stack(must_ignore)).sum())

    print(f'Paired replay: {SAMPLE_SIZE} images; restored GT={removed_count}; protected anchors={skipped_regions}; '
          f'baseline errors={old_errors}; B2 errors on those anchors={new_errors}; '
          f'Ignore background gradients={ignore_background_gradients}')
    if old_errors != 473 or new_errors or not skipped_regions or ignore_background_gradients:
        raise ValueError('Expected baseline 473, no B2 or Ignore background errors and nonzero Ignore coverage')
    print('[PASS] Small-face replay on identical augmented pixels')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source', type=Path, required=True, help='Unmodified experiment B (315e256).')
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True, help='Experiment B epoch 215 best.pth.')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    replay(args.baseline_source, args.train_data, args.weights, torch.device(args.device))


if __name__ == '__main__':
    main()
