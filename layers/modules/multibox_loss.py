import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.box_utils import match


class MultiBoxLoss(nn.Module):
    """原 RetinaFace 回归损失和 7:1 难负样本挖掘，跳过 Ignore Anchor。"""

    def __init__(self, priors, threshold, neg_pos_ratio, variance=(0.1, 0.2), device=torch.device("cpu")):
        super().__init__()
        self.register_buffer("priors", priors.to(device=device, dtype=torch.float32))
        self.threshold = threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.variance = variance

    def forward(self, predictions, ground_truth):
        loc_preds, conf_preds, landmark_preds = (p.float() for p in predictions)
        loc_targets = torch.zeros_like(loc_preds)
        landm_targets = torch.zeros_like(landmark_preds)
        conf_targets = torch.zeros(conf_preds.shape[:2], device=conf_preds.device, dtype=torch.long)
        landmark_mask = torch.zeros_like(conf_targets, dtype=torch.bool)

        for idx, target in enumerate(ground_truth):
            result = match(
                self.threshold, target[:, :4], self.priors, self.variance,
                target[:, 14], target[:, 4:14], loc_targets, conf_targets, landm_targets, idx,
            )
            landmark_mask[idx] = result.landmark_mask

        pos_mask = conf_targets > 0
        neg_candidate_mask = conf_targets == 0
        num_pos = pos_mask.sum(dim=1, keepdim=True)
        num_neg = torch.minimum(self.neg_pos_ratio * num_pos, neg_candidate_mask.sum(dim=1, keepdim=True))
        with torch.no_grad():
            # 背景的交叉熵用于排序；禁用正样本和 Ignore 的候选资格。
            costs = -F.log_softmax(conf_preds, dim=2)[:, :, 0]
            costs.masked_fill_(~neg_candidate_mask, -torch.inf)
            rank = costs.argsort(dim=1, descending=True).argsort(dim=1)
            neg_mask = neg_candidate_mask & (rank < num_neg)

        selected = pos_mask | neg_mask
        loc_loss = F.smooth_l1_loss(loc_preds[pos_mask], loc_targets[pos_mask], reduction="sum")
        conf_loss = F.cross_entropy(conf_preds[selected], conf_targets[selected], reduction="sum")
        landm_loss = F.smooth_l1_loss(
            landmark_preds[landmark_mask], landm_targets[landmark_mask], reduction="sum",
        )
        denom = num_pos.sum().clamp_min(1)
        return loc_loss / denom, conf_loss / denom, landm_loss / landmark_mask.sum().clamp_min(1)
