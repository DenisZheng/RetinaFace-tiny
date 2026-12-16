import unittest

import torch

from layers import MultiBoxLoss
from utils.box_utils import _atss_positive_mask, decode, match


VARIANCE = (0.1, 0.2)


class ATSSAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.priors = torch.tensor([
            [40., 40., 8., 8.], [42., 40., 8., 8.],
            [40., 40., 16., 16.], [46., 40., 16., 16.],
        ])
        boxes = torch.tensor([
            [36., 36., 44., 44.],
            [38., 36., 46., 44.],
            [39., 39., 41., 41.],
        ])
        points = torch.tensor([
            [38., 38., 42., 38., 40., 40., 38., 42., 42., 42.],
            [-1.] * 10,
            [40.] * 10,
        ])
        self.targets = torch.cat((boxes, points, torch.tensor([[1.], [-1.], [1.]])), dim=1)

    def run_match(self, target):
        loc = torch.zeros((1, len(self.priors), 4))
        conf = torch.zeros((1, len(self.priors)), dtype=torch.long)
        landmarks = torch.zeros((1, len(self.priors), 10))
        result = match(
            .35, target[:, :4], self.priors, VARIANCE, target[:, 14], target[:, 4:14],
            loc, conf, landmarks, 0, assigner="atss", atss_level_counts=(2, 2), atss_topk=1,
        )
        decoded = decode(loc[0, conf[0] == 1], self.priors[conf[0] == 1], VARIANCE)
        return conf[0], result, decoded, landmarks[0]

    def test_adaptive_threshold_and_center_inside_filter(self):
        boxes = torch.tensor([[.2, .2, .8, .8]])
        priors = torch.tensor([
            [.5, .5, .6, .6], [.55, .5, .6, .6], [.1, .1, .6, .6], [.12, .1, .6, .6],
            [.5, .55, .7, .7], [.45, .5, .7, .7], [.95, .95, .7, .7], [.96, .95, .7, .7],
        ])
        overlaps = torch.tensor([[.9, .8, .1, .1, .7, .6, .0, .0]])
        positive = _atss_positive_mask(overlaps, boxes, priors, (4, 4), topk=2)
        # 每层只取距 GT 中心最近的两个 Anchor；mean+std 仅保留最高质量候选。
        self.assertEqual(positive.tolist(), [[True, False, False, False, False, False, False, False]])

    def test_atss_matching_is_stable_under_annotation_order_and_covers_valid_faces(self):
        original = self.run_match(self.targets)
        reversed_order = self.run_match(self.targets.flip(0))
        self.assertEqual(original[0].tolist(), reversed_order[0].tolist())
        torch.testing.assert_close(original[2], reversed_order[2], rtol=0, atol=0)
        self.assertTrue((original[0] == 1).any())
        self.assertTrue(original[1].landmark_mask.any())
        self.assertTrue(torch.equal(original[3], reversed_order[3]))

    def test_b4_qfl_no_hnm_loss_has_finite_gradients(self):
        criterion = MultiBoxLoss(
            self.priors, .35, 7, VARIANCE, cls_loss="qfl", qfl_beta=2.0,
            use_hnm=False, assigner="atss", atss_level_counts=(2, 2), atss_topk=1,
        )
        predictions = (
            torch.zeros((1, 4, 4), requires_grad=True),
            torch.tensor([[[0., 0.], [0., 1.], [0., 0.], [0., 1.]]], requires_grad=True),
            torch.zeros((1, 4, 10), requires_grad=True),
        )
        losses = criterion(predictions, [self.targets])
        self.assertTrue(all(torch.isfinite(loss).item() for loss in losses))
        sum(losses).backward()
        self.assertTrue(all(torch.isfinite(pred.grad).all().item() for pred in predictions))

    def test_atss_requires_valid_feature_level_partition(self):
        with self.assertRaisesRegex(ValueError, "ATSS level counts"):
            _atss_positive_mask(torch.ones((1, 4)), torch.tensor([[0., 0., 1., 1.]]),
                               self.priors, (3,), topk=1)


if __name__ == "__main__":
    unittest.main()
