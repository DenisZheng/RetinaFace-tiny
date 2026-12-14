from collections import deque
from typing import NamedTuple, Tuple

import numpy as np

import torch
from torch import nn, Tensor


def xywh2xyxy(boxes: Tensor | np.ndarray) -> Tensor | np.ndarray:
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = boxes.clone() if isinstance(boxes, torch.Tensor) else np.copy(boxes)
    y[..., 0] = boxes[..., 0] - boxes[..., 2] / 2  # top left x
    y[..., 1] = boxes[..., 1] - boxes[..., 3] / 2  # top left y
    y[..., 2] = boxes[..., 0] + boxes[..., 2] / 2  # bottom right x
    y[..., 3] = boxes[..., 1] + boxes[..., 3] / 2  # bottom right y

    return y


def xyxy2xywh(boxes: Tensor | np.ndarray) -> Tensor | np.ndarray:
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right."""
    y = boxes.clone() if isinstance(boxes, torch.Tensor) else np.copy(boxes)
    y[..., 0] = (boxes[..., 0] + boxes[..., 2]) / 2  # x center
    y[..., 1] = (boxes[..., 1] + boxes[..., 3]) / 2  # y center
    y[..., 2] = boxes[..., 2] - boxes[..., 0]  # width
    y[..., 3] = boxes[..., 3] - boxes[..., 1]  # height

    return y


def _box_inter_union(boxes1: Tensor, boxes2: Tensor) -> Tuple[Tensor, Tensor]:
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]

    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

    union = area1[:, None] + area2 - inter

    return inter, union


def jaccard(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """
    Return intersection-over-union (Jaccard index) between two sets of boxes.

    Both sets of boxes are expected to be in ``(x1, y1, x2, y2)`` format with
    ``0 <= x1 < x2`` and ``0 <= y1 < y2``.

    Args:
        boxes1 (Tensor[N, 4]): first set of boxes
        boxes2 (Tensor[M, 4]): second set of boxes

    Returns:
        Tensor[N, M]: the NxM matrix containing the pairwise IoU values for every element in boxes1 and boxes2
    """

    inter, union = _box_inter_union(boxes1, boxes2)
    iou = inter / union
    return iou


def matrix_iou(a, b):
    """
    return iou of a and b, numpy version for data augenmentation
    """
    lt = np.maximum(a[:, np.newaxis, :2], b[:, :2])
    rb = np.minimum(a[:, np.newaxis, 2:], b[:, 2:])

    area_i = np.prod(rb - lt, axis=2) * (lt < rb).all(axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return area_i / (area_a[:, np.newaxis] + area_b - area_i)


def matrix_iof(a, b):
    """
    return iof of a and b, numpy version for data augenmentation
    """
    lt = np.maximum(a[:, np.newaxis, :2], b[:, :2])
    rb = np.minimum(a[:, np.newaxis, 2:], b[:, 2:])

    area_i = np.prod(rb - lt, axis=2) * (lt < rb).all(axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    return area_i / np.maximum(area_a[:, np.newaxis], 1)


MIN_GT_IOU = 0.2
IGNORE_GT_COVERAGE = 0.5
IGNORE_MAX_AREA_RATIO = 16.0
IGNORE_MIN_LIMIT_PRIOR_RATIO = 4.01  # 极小脸跨网格缝时允许 16px Anchor（最小 8px 的两倍边长）。


class PriorMatch(NamedTuple):
    # 只有正样本记录原始 GT 行号；五点有效性不再与分类标签共用。
    gt_indices: Tensor
    best_iou: Tensor
    landmark_mask: Tensor


def _augment_matching(root, candidates, owners, assigned):
    """沿交替路径找空 Anchor；找到后向后换位，已匹配的人脸不会丢失。"""
    queue = deque([root])
    visited = {root}
    requested_by = {}
    while queue:
        gt = queue.popleft()
        for anchor in candidates[gt]:
            if anchor in requested_by:
                continue
            requested_by[anchor] = gt
            owner = owners[anchor]
            if owner < 0:
                while anchor >= 0:
                    gt = requested_by[anchor]
                    owners[anchor] = gt
                    anchor, assigned[gt] = assigned[gt], anchor
                return
            if owner not in visited:
                visited.add(owner)
                queue.append(owner)


def _force_unique_priors(overlaps, eligible):
    """保留高 IoU 的贪心起点，用增广路径最大化已匹配 GT 数量。"""
    forced = torch.full((overlaps.size(1),), -1, dtype=torch.long, device=overlaps.device)
    pending = eligible.nonzero(as_tuple=True)[0]
    expected, matched = len(pending), 0
    while len(pending):
        strength, proposal = overlaps[pending].masked_fill(forced >= 0, -1).max(dim=1)
        acceptable = strength >= MIN_GT_IOU
        pending, proposal, strength = pending[acceptable], proposal[acceptable], strength[acceptable]
        if not len(pending):
            break

        # 同一轮先按 IoU 排序，再按 Anchor 分组；质量打平时遵循 GT 的固定顺序。
        by_iou = strength.argsort(descending=True, stable=True)
        ranked = by_iou[proposal[by_iou].argsort(stable=True)]
        ordered = proposal[ranked]
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[1:] = ordered[1:] != ordered[:-1]
        winners = ranked[first]
        forced[proposal[winners]] = pending[winners]
        matched += len(winners)
        retry = torch.ones_like(pending, dtype=torch.bool)
        retry[winners] = False
        pending = pending[retry]
    if matched == expected:
        return forced

    # 只有贪心遗漏有效 GT 才搬运稀疏边；按 IoU、Anchor 序号及固定 GT 顺序决策。
    gt_rows, anchors = ((overlaps >= MIN_GT_IOU) & eligible[:, None]).nonzero(as_tuple=True)
    ranked = [[] for _ in range(overlaps.size(0))]
    for gt, anchor, quality in zip(gt_rows.tolist(), anchors.tolist(), overlaps[gt_rows, anchors].tolist()):
        ranked[gt].append((-quality, anchor))
    candidates = [[anchor for _, anchor in sorted(edges)] for edges in ranked]
    owners = forced.tolist()
    assigned = [-1] * len(candidates)
    for anchor, gt in enumerate(owners):
        if gt >= 0:
            assigned[gt] = anchor
    for gt, choices in enumerate(candidates):
        if choices and assigned[gt] < 0:
            _augment_matching(gt, candidates, owners, assigned)
    return forced.new_tensor(owners)


def _atss_positive_mask(overlaps, boxes, priors, level_counts, topk):
    """ATSS: 每层选中心距离最近的候选，按 mean+std IoU 和中心点条件分配。"""
    if sum(level_counts) != priors.size(0) or not level_counts:
        raise ValueError("ATSS level counts must partition all priors")
    gt_centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    prior_centers = priors[:, :2]
    candidate_parts = []
    start = 0
    for count in level_counts:
        stop = start + count
        distances = torch.cdist(gt_centers, prior_centers[start:stop]).square()
        k = min(topk, count)
        candidate_parts.append(torch.topk(distances, k, dim=1, largest=False, sorted=True).indices + start)
        start = stop
    candidate_indices = torch.cat(candidate_parts, dim=1)
    candidate_ious = overlaps.gather(1, candidate_indices)
    threshold = candidate_ious.mean(dim=1) + candidate_ious.std(dim=1, unbiased=False)
    candidate_mask = torch.zeros_like(overlaps, dtype=torch.bool)
    candidate_mask.scatter_(1, candidate_indices, True)
    lt = boxes[:, None, :2]
    rb = boxes[:, None, 2:]
    centers = prior_centers[None, :, :]
    inside = ((centers > lt).all(dim=2) & (centers < rb).all(dim=2))
    return candidate_mask & inside & (overlaps >= threshold[:, None])


@torch.no_grad()
def match(
    overlap_threshold,
    gt_boxes,
    prior_boxes,
    variances,
    gt_labels,
    landmarks,
    loc_targets,
    conf_targets,
    landm_targets,
    batch_idx,
    assigner="fixed",
    atss_level_counts=None,
    atss_topk=9,
):
    """Fixed IoU 或 ATSS 匹配；分类标签 1/0/-1 分别为人脸、背景和忽略。"""
    loc, conf, landm = loc_targets[batch_idx], conf_targets[batch_idx], landm_targets[batch_idx]
    loc.zero_()
    conf.zero_()
    landm.zero_()
    gt_indices = torch.full_like(conf, -1)
    landmark_mask = torch.zeros_like(conf, dtype=torch.bool)
    if not len(gt_boxes) or not len(prior_boxes):
        return PriorMatch(gt_indices, prior_boxes.new_zeros(len(gt_boxes)), landmark_mask)

    # 先用坐标给 GT 排固定顺序；同框时优先保留有五点的标注，再按五点坐标打破平局。
    annotations = torch.cat((gt_boxes, -gt_labels[:, None], landmarks), dim=1)
    keys = annotations.cpu().numpy()
    order = torch.as_tensor(np.lexsort(keys.T[::-1]), device=prior_boxes.device)
    canonical = annotations.to(prior_boxes)[order]
    boxes = canonical[:, :4]
    inter, union = _box_inter_union(boxes, xywh2xyxy(prior_boxes))
    overlaps = inter / union.clamp_min(torch.finfo(union.dtype).tiny)
    best_iou = overlaps.amax(dim=1)
    eligible = best_iou >= MIN_GT_IOU
    forced = _force_unique_priors(overlaps, eligible)
    forced_mask = forced >= 0
    if assigner == "atss":
        if atss_level_counts is None or atss_topk <= 0:
            raise ValueError("ATSS requires per-level anchor counts and positive topk")
        adaptive = _atss_positive_mask(overlaps, boxes, prior_boxes, atss_level_counts, atss_topk)
        adaptive_overlap, adaptive_gt = overlaps.masked_fill(~adaptive, -1).max(dim=0)
        pos = forced_mask | (adaptive_overlap >= 0)
        rows = torch.where(forced_mask, forced, adaptive_gt)[pos]
    elif assigner == "fixed":
        best_overlap, best_gt = overlaps.masked_fill(~eligible[:, None], -1).max(dim=0)
        pos = forced_mask | (best_overlap >= overlap_threshold)
        rows = torch.where(forced_mask, forced, best_gt)[pos]
    else:
        raise ValueError(f"Unsupported anchor assigner: {assigner}")
    gt_indices[pos] = order[rows]
    covered = torch.zeros_like(eligible)
    covered.index_fill_(0, rows, True)

    # 同时限制覆盖率和 Anchor 尺度，避免一张极小脸屏蔽整层大框；正样本仍优先。
    gt_area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
    needs_ignore = (~covered) & (gt_area > 0)
    unmatched_area = gt_area[needs_ignore, None]
    prior_area = prior_boxes[:, 2:].prod(dim=1)
    max_ignore_area = (unmatched_area * IGNORE_MAX_AREA_RATIO).clamp_min(
        prior_area.min() * IGNORE_MIN_LIMIT_PRIOR_RATIO,
    )
    ignore = ((inter[needs_ignore] >= unmatched_area * IGNORE_GT_COVERAGE)
              & (prior_area <= max_ignore_area)).any(dim=0)
    conf[ignore & ~pos] = -1
    conf[pos] = 1
    loc[pos] = encode(boxes[rows], prior_boxes[pos], variances)
    landmark_mask[pos] = canonical[rows, 4] < 0
    if landmark_mask.any():
        if assigner == "fixed":
            matched_gt = torch.where(forced_mask, forced, best_gt)
        else:
            matched_gt = torch.where(forced_mask, forced, adaptive_gt)
        point_rows = matched_gt[landmark_mask]
        landm[landmark_mask] = encode_landmarks(canonical[point_rows, 5:], prior_boxes[landmark_mask], variances)

    best_iou_by_gt = torch.empty_like(best_iou)
    best_iou_by_gt[order] = best_iou
    return PriorMatch(gt_indices, best_iou_by_gt, landmark_mask)


def encode(matched, priors, variances):
    """
    Encode the coordinates of ground truth boxes based on jaccard overlap with the prior boxes.
    This encoded format is used during training to compare against the model's predictions.

    Args:
        matched (torch.Tensor): Ground truth coordinates for each prior in point-form, shape: [num_priors, 4].
        priors (torch.Tensor): Prior boxes in center-offset form, shape: [num_priors, 4].
        variances (list[float]): Variances of prior boxes

    Returns:
        torch.Tensor: Encoded boxes, Shape: [num_priors, 4]
    """

    # Calculate centers of ground truth boxes
    g_cxcy = (matched[:, :2] + matched[:, 2:])/2 - priors[:, :2]

    # Normalize the centers with the size of the priors and variances
    g_cxcy /= (variances[0] * priors[:, 2:])

    # Calculate the sizes of the ground truth boxes
    g_wh = (matched[:, 2:] - matched[:, :2]) / priors[:, 2:]
    g_wh = torch.log(g_wh) / variances[1]  # Use log to transform the scale

    # Concatenate normalized centers and sizes to get the encoded boxes
    encoded_boxes = torch.cat([g_cxcy, g_wh], dim=1)  # Concatenation along the last dimension

    return encoded_boxes


def encode_landmarks(matched, priors, variances):
    """
    Encode the variances from the prior boxes into the ground truth landmark coordinates.

    This function encodes the offset between the ground truth landmarks and the prior boxes (anchors) for use in
    localization loss during training. The encoding process adjusts the landmark coordinates using the variances
    and the dimensions of the prior boxes.

    Args:
        matched (tensor): Ground truth landmark coordinates matched to each prior box.
            Shape: [num_priors, 10], where each prior contains 5 landmark (x, y) pairs.
        priors (tensor): Prior boxes in center-offset form.
            Shape: [num_priors, 4], where each prior box contains (cx, cy, width, height).
        variances (list[float]): Variances used to scale the offset between the ground truth landmarks
            and the priors during encoding.

    Returns:
        g_cxcy (tensor): Encoded landmark offsets.
            Shape: [num_priors, 10], where each row contains the encoded (x, y) coordinates for 5 landmarks.
    """

    # Reshape matched landmarks into 5 points with 2 coordinates each (x, y)
    matched = matched.view(matched.size(0), 5, 2)

    # Extract priors' center coordinates (cx, cy) and width, height (w, h)
    priors_cx = priors[:, 0].view(-1, 1)
    priors_cy = priors[:, 1].view(-1, 1)
    priors_w = priors[:, 2].view(-1, 1)
    priors_h = priors[:, 3].view(-1, 1)

    # Compute the center offset between matched and prior landmarks
    g_cxcy = matched - torch.stack([priors_cx, priors_cy], dim=2)

    # Normalize by the variance-scaled width and height
    g_cxcy /= variances[0] * torch.stack([priors_w, priors_h], dim=2)

    # Flatten the landmark coordinates back to [num_priors, 10]
    g_cxcy = g_cxcy.view(g_cxcy.size(0), -1)

    return g_cxcy


def decode(loc, priors, variances):
    """
    Decode locations from predictions using priors to undo
    the encoding done for offset regression at train time.

    Args:
        loc (tensor): Location predictions for loc layers, shape: [num_priors, 4]
        priors (tensor): Prior boxes in center-offset form, shape: [num_priors, 4]
        variances (list[float]): Variances of prior boxes

    Returns:
        tensor: Decoded bounding box predictions
    """
    # Compute centers of predicted boxes
    cxcy = priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:]

    # Compute widths and heights of predicted boxes
    wh = priors[:, 2:] * torch.exp(loc[:, 2:] * variances[1])

    # Convert center, size to corner coordinates
    boxes = torch.empty_like(loc)
    boxes[:, :2] = cxcy - wh / 2  # xmin, ymin
    boxes[:, 2:] = cxcy + wh / 2  # xmax, ymax

    return boxes


def decode_landmarks(predictions, priors, variances):
    """
    Decode landmarks from predictions using prior boxes to reverse the encoding done during training.

    Args:
        predictions (tensor): Landmark predictions for localization layers.
            Shape: [num_priors, 10] where each prior contains 5 landmark (x, y) pairs.
        priors (tensor): Prior boxes in center-offset form.
            Shape: [num_priors, 4], where each prior has (cx, cy, width, height).
        variances (list[float]): Variances of the prior boxes to scale the decoded values.

    Returns:
        landmarks (tensor): Decoded landmark predictions.
            Shape: [num_priors, 10] where each row contains the decoded (x, y) pairs for 5 landmarks.
    """

    # Reshape predictions to [num_priors, 5, 2] to handle each pair (x, y) in a batch
    predictions = predictions.view(predictions.size(0), 5, 2)

    # Perform the same operation on all landmark pairs at once
    landmarks = priors[:, :2].unsqueeze(1) + predictions * variances[0] * priors[:, 2:].unsqueeze(1)

    # Flatten back to [num_priors, 10]
    landmarks = landmarks.view(landmarks.size(0), -1)

    return landmarks


def log_sum_exp(x):
    """
    Utility function for computing log_sum_exp.
    This function is used to compute the log of the sum of exponentials of input elements.

    Args:
        x (torch.Tensor): conf_preds from conf layers

    Returns:
        torch.Tensor: The result of the log_sum_exp computation.
    """
    return torch.logsumexp(x, dim=1, keepdim=True)


def nms(dets, threshold):
    """
    Apply Non-Maximum Suppression (NMS) to reduce overlapping bounding boxes based on a threshold.

    Args:
        dets (numpy.ndarray): Array of detections with each row as [x1, y1, x2, y2, score].
        threshold (float): IoU threshold for suppression.

    Returns:
        list: Indices of bounding boxes retained after suppression.
    """
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= threshold)[0]
        order = order[inds + 1]

    return keep
