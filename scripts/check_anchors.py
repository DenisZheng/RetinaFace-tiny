import argparse
from collections import Counter
from itertools import islice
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
from utils.box_utils import decode, jaccard, match, xywh2xyxy
from utils.dataset import WiderFaceDetection
from utils.transform import Augmentation, BGR_MEAN


def _train_targets(cfg, root, batch_size, num_workers, num_batches):
    dataset = WiderFaceDetection(
        root, Augmentation(cfg["image_size"], BGR_MEAN, scale_min_face_size=True), skip_empty=True,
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
            scale = min(height / original_h, width / original_w)
            target[:, 0:14:2] = (target[:, 0:14:2] * scale + (width - original_w * scale) / 2) / width
            target[:, 1:14:2] = (target[:, 1:14:2] * scale + (height - original_h * scale) / 2) / height

        boxes = target[:, :4].clamp_(0, 1)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        yield target[valid]


def check_coverage(targets, cfg, height, width, train_aug, iou_threshold):
    priorbox = PriorBox(cfg, (height, width))
    priors = priorbox.generate_anchors()
    priors_xyxy = xywh2xyxy(priors)
    sizes = []
    for step, (fh, fw), min_sizes in zip(cfg["steps"], priorbox.feature_maps, cfg["min_sizes"]):
        print(f"Stride {step}: {fh}x{fw} HxW, {fh * fw * len(min_sizes)} anchors")
        sizes.extend(min_sizes * (fh * fw))
    if len(priors) != len(sizes):
        raise ValueError("PriorBox length does not match the scale layout")
    if not train_aug and (priorbox.feature_maps != [[12, 16], [6, 8], [3, 4]] or len(priors) != 504):
        raise ValueError("Expected 12x16, 6x8, 3x4 feature maps and 504 deployment anchors")

    sizes = torch.tensor(sizes)
    loc = torch.empty((1, len(priors), 4))
    conf = torch.empty((1, len(priors)), dtype=torch.long)
    landm = torch.empty((1, len(priors), 10))
    positives = Counter()
    ious = []
    face_sizes = []
    max_error = 0.0
    images = 0
    for target in targets:
        images += 1
        if not len(target):
            continue
        boxes = target[:, :4]
        size_px = (boxes[:, 2:] - boxes[:, :2]) * boxes.new_tensor([width, height])
        face_sizes.append(size_px.prod(dim=1).sqrt())
        ious.append(jaccard(boxes, priors_xyxy).amax(dim=1))

        # 直接复用训练的 match（包含低于 0.2 的过滤），避免统计到训练没有的正样本。
        match(iou_threshold, boxes, priors, cfg["variance"], target[:, 14], target[:, 4:14], loc, conf, landm, 0)
        pos = conf[0] != 0
        positives.update(sizes[pos].tolist())
        if not torch.any(pos):
            continue
        decoded = decode(loc[0, pos], priors[pos], cfg["variance"])
        # match 不返回 GT 索引；每个解码框都必须能回到其中一个原始框。
        errors = (decoded[:, None] - boxes[None]).abs().amax(dim=2).amin(dim=1)
        error = float(errors.max())
        if not math.isfinite(error):
            raise ValueError("Non-finite BBox round-trip error")
        max_error = max(max_error, error)

    total_pos = sum(positives.values())
    if not ious or not total_pos:
        raise ValueError("No valid faces or positive anchors were found")
    all_ious = torch.cat(ious)
    all_sizes = torch.cat(face_sizes)
    small_faces = int(((all_sizes >= 8) & (all_sizes < 16)).sum())
    print(f"Total anchors: {len(priors)}; images: {images}; faces: {len(all_ious)}; [8, 16)px: {small_faces}")
    print(f"Best GT IoU >= {iou_threshold:g}: {(all_ious >= iou_threshold).float().mean():.2%}")
    for step, min_sizes in zip(cfg["steps"], cfg["min_sizes"]):
        detail = ", ".join(f"{ms}px={positives[ms]}" for ms in min_sizes)
        print(f"Stride {step} positives: {sum(positives[ms] for ms in min_sizes)} ({detail})")
    print(f"BBox round-trip max abs error: {max_error:.3e}")
    if max_error > 1e-5:
        raise ValueError("BBox round-trip error exceeds 1e-5")
    if train_aug and (small_faces == 0 or positives[8] < max(10, math.ceil(total_pos / 100))):
        raise ValueError("Insufficient 8-16px faces or 8px-anchor positives; check data and training crops")
    print("[PASS] Anchor coverage and BBox decoding")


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
        check_coverage(targets, cfg, size, size, True, args.iou_threshold)
    else:
        height, width = 96, 128
        targets = _deploy_targets(root, args.max_images, height, width, args.resize_mode)
        check_coverage(targets, cfg, height, width, False, args.iou_threshold)


if __name__ == "__main__":
    main()
