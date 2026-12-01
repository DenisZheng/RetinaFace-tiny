import argparse
from collections import Counter
from itertools import islice
import json
import math
from pathlib import Path
import random
import sys

import torch
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MOBILENET_V2_035, get_config
from layers import PriorBox
from utils.box_utils import MIN_GT_IOU, decode, match
from utils.dataset import WiderFaceDetection
from utils.transform import Augmentation, letterbox_bgr


def _train_targets(cfg, root, batch_size, num_workers, num_batches):
    dataset = WiderFaceDetection(
        root, Augmentation.from_config(cfg), skip_empty=True,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=dataset.collate_fn,
    )
    for _, targets in islice(loader, num_batches):
        yield from targets


def _deploy_targets(root, max_images, height, width, resize_mode):
    dataset = WiderFaceDetection(root, allow_bbox_only=True)
    for i in range(min(len(dataset), max_images)):
        image, labels = dataset[i]
        original_h, original_w = image.shape[:2]
        target = torch.from_numpy(labels)
        if resize_mode == "stretch":
            target[:, 0:14:2] /= original_w
            target[:, 1:14:2] /= original_h
        else:
            _, (sx, sy), (left, top) = letterbox_bgr(image.numpy(), height, width)
            target[:, 0:14:2] = (target[:, 0:14:2] * sx + left) / width
            target[:, 1:14:2] = (target[:, 1:14:2] * sy + top) / height

        boxes = target[:, :4].clamp_(0, 1)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        yield target[valid]


def check_coverage(targets, cfg, height, width, train_aug, iou_threshold):
    priorbox = PriorBox(cfg, (height, width))
    priors = priorbox.generate_anchors()
    sizes = []
    for step, (fh, fw), min_sizes in zip(cfg["steps"], priorbox.feature_maps, cfg["min_sizes"]):
        print(f"Stride {step}: {fh}x{fw} HxW, {fh * fw * len(min_sizes)} anchors")
        sizes.extend(min_sizes * (fh * fw))
    if len(priors) != len(sizes):
        raise ValueError("PriorBox length does not match the scale layout")
    if not train_aug and (priorbox.feature_maps != [[12, 16], [6, 8], [3, 4]] or len(priors) != 504):
        raise ValueError("Expected 12x16, 6x8, 3x4 feature maps and 504 deployment anchors")

    sizes = torch.tensor(sizes)
    loc = torch.zeros((1, len(priors), 4))
    conf = torch.zeros((1, len(priors)), dtype=torch.long)
    landm = torch.zeros((1, len(priors), 10))
    positives = Counter()
    records = []
    max_error = 0.0
    images = ignored = 0
    for target in targets:
        images += 1
        if not len(target):
            continue
        boxes = target[:, :4]
        size_px = (boxes[:, 2:] - boxes[:, :2]) * boxes.new_tensor([width, height])
        result = match(iou_threshold, boxes, priors, cfg["variance"], target[:, 14], target[:, 4:14], loc, conf, landm, 0)
        pos = conf[0] > 0
        hits = torch.bincount(result.gt_indices[pos], minlength=len(boxes))
        if (hits[result.best_iou < MIN_GT_IOU] > 0).any():
            raise ValueError("A GT below the force-match IoU floor received a positive")
        records.append(torch.stack((size_px.amin(dim=1), result.best_iou, hits), dim=1))
        ignored += int((conf[0] < 0).sum())
        positives.update(sizes[pos].tolist())
        if not torch.any(pos):
            continue
        decoded = decode(loc[0, pos], priors[pos], cfg["variance"])
        error = float((decoded - boxes[result.gt_indices[pos]]).abs().amax())
        if not math.isfinite(error):
            raise ValueError("Non-finite BBox round-trip error")
        max_error = max(max_error, error)

    total_pos = sum(positives.values())
    if not records or not total_pos:
        raise ValueError("No valid faces or positive anchors were found")
    short, best_iou, hits = torch.cat(records).T
    eligible = best_iou >= MIN_GT_IOU
    unmatched = hits == 0
    eligible_unmatched = int((eligible & unmatched).sum())
    counts = {}
    for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, math.inf)):
        group = (short >= lo) & (short < hi)
        stats = {"gt": int(group.sum()), "iou_ge_0_2": int((group & eligible).sum()),
                 "matched": int((group & ~unmatched).sum()),
                 "eligible_unmatched": int((group & eligible & unmatched).sum())}
        label = f"[{lo}, {hi}) px"
        counts[label] = stats
        print(f"Short side {label}: {stats}")
    print(f"Total anchors: {len(priors)}; images: {images}; faces: {len(best_iou)}; ignored anchors: {ignored}")
    print(f"Best GT IoU >= {MIN_GT_IOU:g}: {int(eligible.sum())}; below: {int((~eligible).sum())}; "
          f"unmatched GT: {int(unmatched.sum())}; eligible_unmatched: {eligible_unmatched}")
    print(f"Best GT IoU >= {iou_threshold:g}: {(best_iou >= iou_threshold).float().mean():.2%}")
    for step, min_sizes in zip(cfg["steps"], cfg["min_sizes"]):
        detail = ", ".join(f"{ms}px={positives[ms]}" for ms in min_sizes)
        print(f"Stride {step} positives: {sum(positives[ms] for ms in min_sizes)} ({detail})")
    print(f"BBox round-trip max abs error: {max_error:.3e}")
    if max_error > 1e-5:
        raise ValueError("BBox round-trip error exceeds 1e-5")
    if train_aug and (not counts["[8, 16) px"]["gt"] or positives[8] < max(10, math.ceil(total_pos / 100))):
        raise ValueError("Insufficient 8-16px faces or 8px-anchor positives; check data and training crops")
    print("[PASS] Anchor coverage and BBox decoding")
    return {
        "images": images, "anchors_per_image": len(priors), "ignored_anchors": ignored,
        "eligible_gt": int(eligible.sum()), "unmatched_gt": int(unmatched.sum()),
        "eligible_unmatched": eligible_unmatched,
        "positives_by_anchor_size": dict(positives), "counts_by_short_side": counts,
        "gt_columns": ["short_side_px", "best_iou", "positive_anchors"],
        "per_gt": [[side, iou, int(n)] for side, iou, n in zip(short.tolist(), best_iou.tolist(), hits.tolist())],
    }

def main():
    parser = argparse.ArgumentParser(description="Check experiment B anchors with actual labels and augmentation")
    parser.add_argument("--network", default=MOBILENET_V2_035, choices=[MOBILENET_V2_035])
    parser.add_argument("--mode", choices=["train_aug", "deploy_128x96"], default="train_aug")
    parser.add_argument("--data-path", type=Path, required=True, help="Dataset directory or its label.txt")
    parser.add_argument("--num-batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--resize-mode", choices=["stretch", "letterbox"], default="stretch")
    parser.add_argument("--iou-threshold", type=float, default=0.35)
    parser.add_argument("--report", type=Path, help="Write per-GT best IoU and positive count as JSON.")
    args = parser.parse_args()
    if min(args.num_batches, args.batch_size, args.max_images) <= 0 or args.num_workers < 0:
        parser.error("Batch count, batch size and max images must be positive; workers must be non-negative")
    if not 0 < args.iou_threshold <= 1:
        parser.error("IoU threshold must be in (0, 1]")

    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cfg = get_config(args.network)
    root = args.data_path.parent if args.data_path.name == "label.txt" else args.data_path
    if args.mode == "train_aug":
        size = cfg["image_size"]
        targets = _train_targets(cfg, root, args.batch_size, args.num_workers, args.num_batches)
        report = check_coverage(targets, cfg, size, size, True, args.iou_threshold)
    else:
        height, width = 96, 128
        targets = _deploy_targets(root, args.max_images, height, width, args.resize_mode)
        report = check_coverage(targets, cfg, height, width, False, args.iou_threshold)
    if args.report:
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
