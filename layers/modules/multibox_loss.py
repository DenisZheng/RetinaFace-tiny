import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.box_utils import decode, match


def _pairwise_iou(boxes1, boxes2):
    """计算逐对预测框与真实框的 IoU，输出裁剪到 [0, 1] 且对异常框返回 0。"""
    lt = torch.maximum(boxes1[:, :2], boxes2[:, :2])
    rb = torch.minimum(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[:, 0] * wh[:, 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_min(0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_min(0.0)
    union = area1 + area2 - inter
    iou = inter / union.clamp_min(1e-7)
    return torch.where(torch.isfinite(iou), iou.clamp(0.0, 1.0), torch.zeros_like(iou))


def _diou_loss(boxes1, boxes2):
    """DIoU = 1 - IoU + 中心点距离 / 最小外接框对角线平方。"""
    iou = _pairwise_iou(boxes1, boxes2)
    center1 = (boxes1[:, :2] + boxes1[:, 2:]) * 0.5
    center2 = (boxes2[:, :2] + boxes2[:, 2:]) * 0.5
    center_distance = (center1 - center2).square().sum(dim=1)
    enclosing_lt = torch.minimum(boxes1[:, :2], boxes2[:, :2])
    enclosing_rb = torch.maximum(boxes1[:, 2:], boxes2[:, 2:])
    enclosing_diagonal = (enclosing_rb - enclosing_lt).square().sum(dim=1).clamp_min(1e-7)
    loss = 1.0 - iou + center_distance / enclosing_diagonal
    return torch.nan_to_num(loss, nan=1.0, posinf=2.0, neginf=0.0).clamp_min(0.0)


class MultiBoxLoss(nn.Module):
    """原 RetinaFace 回归损失和 7:1 难负样本挖掘，支持 CE 或 QFL 分类损失，跳过 Ignore Anchor。"""

    def __init__(
        self,
        priors,
        threshold,
        neg_pos_ratio,
        variance=(0.1, 0.2),
        device=torch.device("cpu"),
        cls_loss="ce",
        qfl_beta=2.0,
        use_hnm=True,
        bbox_loss="smooth_l1",
        assigner="fixed",
        atss_level_counts=None,
        atss_topk=9,
    ):
        super().__init__()
        if cls_loss not in ("ce", "qfl"):
            raise ValueError(f"Unsupported cls_loss: {cls_loss}")
        if bbox_loss not in ("smooth_l1", "diou"):
            raise ValueError(f"Unsupported bbox_loss: {bbox_loss}")
        if assigner not in ("fixed", "atss"):
            raise ValueError(f"Unsupported anchor assigner: {assigner}")
        if assigner == "atss" and (not atss_level_counts or atss_topk <= 0):
            raise ValueError("ATSS requires per-level anchor counts and positive topk")
        if qfl_beta < 0:
            raise ValueError(f"qfl_beta must be non-negative, got {qfl_beta}")
        self.register_buffer("priors", priors.to(device=device, dtype=torch.float32))
        self.threshold = threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.variance = variance
        self.cls_loss = cls_loss
        self.qfl_beta = float(qfl_beta)
        self.use_hnm = bool(use_hnm)
        self.bbox_loss = bbox_loss
        self.assigner = assigner
        self.atss_level_counts = tuple(atss_level_counts) if atss_level_counts is not None else None
        self.atss_topk = int(atss_topk)

    def forward(self, predictions, ground_truth):
        loc_preds, conf_preds, landmark_preds = (p.float() for p in predictions)
        loc_targets = torch.zeros_like(loc_preds)
        landm_targets = torch.zeros_like(landmark_preds)
        conf_targets = torch.zeros(conf_preds.shape[:2], device=conf_preds.device, dtype=torch.long)
        landmark_mask = torch.zeros_like(conf_targets, dtype=torch.bool)
        quality_targets = (
            torch.zeros(conf_preds.shape[:2], device=conf_preds.device, dtype=torch.float32)
            if self.cls_loss == "qfl" else None
        )

        for idx, target in enumerate(ground_truth):
            result = match(
                self.threshold, target[:, :4], self.priors, self.variance,
                target[:, 14], target[:, 4:14], loc_targets, conf_targets, landm_targets, idx,
                assigner=self.assigner, atss_level_counts=self.atss_level_counts, atss_topk=self.atss_topk,
            )
            landmark_mask[idx] = result.landmark_mask
            if quality_targets is not None:
                pos = result.gt_indices >= 0
                if pos.any():
                    with torch.no_grad():
                        pred_boxes = decode(loc_preds[idx, pos].detach(), self.priors[pos], self.variance)
                        gt_boxes = target[result.gt_indices[pos], :4].to(pred_boxes.dtype)
                        quality_targets[idx, pos] = _pairwise_iou(pred_boxes, gt_boxes)

        pos_mask = conf_targets > 0
        neg_candidate_mask = conf_targets == 0
        num_pos = pos_mask.sum(dim=1, keepdim=True)
        if self.use_hnm:
            num_neg = torch.minimum(self.neg_pos_ratio * num_pos, neg_candidate_mask.sum(dim=1, keepdim=True))
            with torch.no_grad():
                # 背景的交叉熵用于排序；禁用正样本和 Ignore 的候选资格。
                costs = -F.log_softmax(conf_preds, dim=2)[:, :, 0]
                costs.masked_fill_(~neg_candidate_mask, -torch.inf)
                rank = costs.argsort(dim=1, descending=True).argsort(dim=1)
                neg_mask = neg_candidate_mask & (rank < num_neg)
        else:
            # 取消 HNM 时保留全部非忽略背景，但整图无正样本时仍与原逻辑一致不计负样本。
            neg_mask = neg_candidate_mask & (num_pos > 0)

        selected = pos_mask | neg_mask
        if pos_mask.any():
            if self.bbox_loss == "diou":
                batch_priors = self.priors.unsqueeze(0).expand_as(loc_preds)
                pred_boxes = decode(loc_preds[pos_mask], batch_priors[pos_mask], self.variance)
                target_boxes = decode(loc_targets[pos_mask], batch_priors[pos_mask], self.variance)
                pred_boxes = torch.nan_to_num(pred_boxes, nan=0.0, posinf=1e4, neginf=-1e4)
                target_boxes = torch.nan_to_num(target_boxes, nan=0.0, posinf=1e4, neginf=-1e4)
                loc_loss = _diou_loss(pred_boxes, target_boxes).sum()
            else:
                loc_loss = F.smooth_l1_loss(loc_preds[pos_mask], loc_targets[pos_mask], reduction="sum")
        else:
            loc_loss = loc_preds.sum() * 0.0
        if self.cls_loss == "qfl":
            # 2 分类头满足 softmax(z)[1] == sigmoid(z1 - z0)，不改动网络结构和推理契约。
            sel_conf = conf_preds[selected]
            face_logits = sel_conf[:, 1] - sel_conf[:, 0]
            target_q = quality_targets[selected]
            probs = torch.sigmoid(face_logits)
            modulating = (target_q - probs).abs().pow(self.qfl_beta)
            bce = F.binary_cross_entropy_with_logits(face_logits, target_q, reduction="none")
            conf_loss = (modulating * bce).sum()
        else:
            conf_loss = F.cross_entropy(conf_preds[selected], conf_targets[selected], reduction="sum")
        landm_loss = F.smooth_l1_loss(
            landmark_preds[landmark_mask], landm_targets[landmark_mask], reduction="sum",
        )
        denom = num_pos.sum().clamp_min(1)
        return loc_loss / denom, conf_loss / denom, landm_loss / landmark_mask.sum().clamp_min(1)
