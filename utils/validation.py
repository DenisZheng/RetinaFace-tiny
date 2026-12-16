import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms

from layers import PriorBox
from utils.box_utils import decode
from utils.dataset import WiderFaceDetection
from utils.transform import letterbox_bgr, letterbox_rgb_raw, normalize_image_size


class ValidationResize:
    def __init__(self, size, input_format: str = "bgr_mean"):
        if input_format not in ("bgr_mean", "rgb_raw"):
            raise ValueError(f"Unsupported input_format: {input_format}")
        self.height, self.width = normalize_image_size(size)
        self.size = self.height if self.height == self.width else (self.height, self.width)
        self.input_format = input_format

    def __call__(self, image, target):
        if self.input_format == "rgb_raw":
            pixels, scale, pad = letterbox_rgb_raw(image, self.height, self.width)
        else:
            pixels, scale, pad = letterbox_bgr(image, self.height, self.width)
        target = target.copy()
        norm_xy = np.array([self.width, self.height], dtype=np.float32)
        target[:, :4] = (target[:, :4] * np.tile(scale, 2) + np.tile(pad, 2)) / np.tile(norm_xy, 2)
        points = target[:, 4:14].reshape(-1, 5, 2)
        valid = (target[:, 14] > 0)[:, None] & (points >= 0).all(axis=2)
        points[valid] = (points[valid] * scale + pad) / norm_xy
        return pixels, target


def validation_loader(root, size, batch_size, num_workers, pin_memory=False, input_format: str = "bgr_mean"):
    dataset = WiderFaceDetection(root, ValidationResize(size, input_format=input_format), allow_bbox_only=True)
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        collate_fn=dataset.collate_fn, pin_memory=pin_memory,
    )


def _match_at_50(boxes, truths):
    # 输入已按分数降序。同一张脸只有首次匹配计为 TP。
    hits = np.zeros(len(boxes), dtype=bool)
    if not len(boxes) or not len(truths):
        return hits
    overlap, best = box_iou(boxes, truths).max(dim=1)
    assigned = set()
    for index in torch.where(overlap >= 0.5)[0].tolist():
        gt = int(best[index])
        if gt not in assigned:
            hits[index] = True
            assigned.add(gt)
    return hits


def _ap50(scores, hits, truth_count):
    if truth_count == 0:
        raise ValueError("Validation AP50 requires at least one valid ground-truth box")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    true_positive = np.cumsum(hits[order], dtype=np.float64)
    recall = np.concatenate(([0.0], true_positive / truth_count, [1.0]))
    precision = np.concatenate(([0.0], true_positive / np.arange(1, len(scores) + 1), [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


@torch.inference_mode()
def evaluate_ap50(model, loader, cfg, device, conf_threshold=0.02, nms_threshold=0.4):
    """固定训练尺度、单类 IoU 0.5 AP，用于选模，不等同官方 Easy/Medium/Hard。"""
    model.eval()
    height, width = normalize_image_size(cfg["image_size"])
    priors = PriorBox(cfg, (height, width)).generate_anchors().to(device)
    scores, hits = [], []
    truth_count = 0
    for images, targets in loader:
        loc, conf, _ = model(images.to(device))
        for offsets, probabilities, target in zip(loc, conf, targets):
            truths = target[:, :4]
            truth_count += len(truths)
            face_scores = probabilities[:, 1]
            mask = face_scores > conf_threshold
            boxes = decode(offsets[mask], priors[mask], cfg["variance"])
            selected_scores = face_scores[mask]
            if not torch.isfinite(boxes).all() or not torch.isfinite(face_scores).all():
                raise ValueError("Validation produced non-finite predictions")
            indices = nms(boxes, selected_scores, nms_threshold)[:750]
            scores.append(selected_scores[indices].cpu().numpy())
            hits.append(_match_at_50(boxes[indices].cpu(), truths))
    if not scores:
        raise ValueError("Validation loader yielded no images")
    return _ap50(np.concatenate(scores), np.concatenate(hits), truth_count)
