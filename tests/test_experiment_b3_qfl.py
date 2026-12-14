from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from config import MOBILENET_V2_035, get_config
from layers import MultiBoxLoss
from layers.modules.multibox_loss import _diou_loss
from models import RetinaFace
from train import main as train, parse_args as train_args
from utils.box_utils import encode


VARIANCE = (0.1, 0.2)


class QualityFocalLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.priors = torch.tensor([[40., 40., 8., 8.], [44., 40., 8., 8.],
                                    [52., 40., 8., 8.], [64., 40., 8., 8.]])
        boxes = torch.tensor([[36., 36., 44., 44.], [37., 36., 43., 44.],
                              [39., 39., 41., 41.], [51., 39., 53., 41.]])
        points = torch.tensor([[38., 38., 42., 38., 40., 40., 38., 42., 42., 42.],
                               [-1.] * 10, [40.] * 10, [52.] * 10])
        self.target = torch.cat((boxes, points, torch.tensor([[1.], [-1.], [1.], [1.]])), dim=1)

    def test_qfl_beta_zero_with_exact_boxes_matches_ce(self):
        loc = torch.zeros((1, 4, 4))
        loc[0, :2] = encode(self.target[:2, :4], self.priors[:2], VARIANCE)
        points = torch.zeros((1, 4, 10))
        cls_ce = torch.tensor([[[0.2, 1.3], [-0.4, 0.7], [0.0, 9.0], [1.1, -0.3]]], requires_grad=True)
        cls_qfl = cls_ce.detach().clone().requires_grad_(True)

        ce = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="ce")
        qfl = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="qfl", qfl_beta=0.0)
        loss_ce = ce((loc, cls_ce, points), [self.target])[1]
        loss_qfl = qfl((loc, cls_qfl, points), [self.target])[1]
        torch.testing.assert_close(loss_qfl, loss_ce, rtol=1e-5, atol=1e-6)
        loss_ce.backward()
        loss_qfl.backward()
        torch.testing.assert_close(cls_qfl.grad, cls_ce.grad, rtol=1e-5, atol=1e-6)

    def test_qfl_penalizes_overconfident_low_iou_positive_and_detaches_loc(self):
        # 正样本 0 预测框严重偏移（低 IoU），但分类置信度虚高；QFL 应拉低人脸 logit。
        loc = torch.zeros((1, 4, 4), requires_grad=True)
        with torch.no_grad():
            loc[0, 0] = torch.tensor([4.0, 0.0, 0.0, 0.0])  # 中心偏移 3.2，与真框仅少量重叠
            loc[0, 1] = encode(self.target[1:2, :4], self.priors[1:2], VARIANCE)[0]
        cls = torch.tensor([[[0.0, 4.0], [0.0, 0.0], [0.0, 12.0], [0.0, 1.0]]], requires_grad=True)
        points = torch.zeros((1, 4, 10), requires_grad=True)

        qfl = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="qfl", qfl_beta=2.0)
        _, conf_loss, _ = qfl((loc, cls, points), [self.target])
        conf_loss.backward()

        # 正样本 0 的 IoU 低于当前概率 sigmoid(4.0)≈0.982，梯度应推低 cls[0, 0, 1]。
        self.assertGreater(cls.grad[0, 0, 1].item(), 0.0)
        self.assertLess(cls.grad[0, 0, 0].item(), 0.0)
        # 正样本 1 的 IoU=1.0 而当前概率 0.5，梯度应推高 cls[0, 1, 1]。
        self.assertLess(cls.grad[0, 1, 1].item(), 0.0)
        # Ignore Anchor 2 零梯度；负样本 3 推低人脸分。
        self.assertEqual(cls.grad[0, 2].count_nonzero().item(), 0)
        self.assertGreater(cls.grad[0, 3, 1].item(), 0.0)
        # 分类损失不向定位分支反传梯度。
        self.assertIsNone(loc.grad)

    def test_qfl_handles_no_positives_and_extreme_loc_without_nan(self):
        qfl = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="qfl", qfl_beta=2.0)
        for target in (self.target[3:], self.target[:0]):
            preds = tuple(torch.ones((1, 4, n), requires_grad=True) for n in (4, 2, 10))
            losses = qfl(preds, [target])
            self.assertEqual([x.item() for x in losses], [0.0, 0.0, 0.0])

        extreme_loc = torch.full((1, 4, 4), 500.0, requires_grad=True)
        cls = torch.zeros((1, 4, 2), requires_grad=True)
        points = torch.zeros((1, 4, 10), requires_grad=True)
        _, conf_loss, _ = qfl((extreme_loc, cls, points), [self.target])
        self.assertTrue(torch.isfinite(conf_loss).item())
        conf_loss.backward()
        self.assertTrue(torch.isfinite(cls.grad).all().item())

    def test_diou_is_zero_for_exact_boxes_and_has_finite_center_gradient(self):
        boxes = self.target[:2, :4].clone().requires_grad_(True)
        exact = self.target[:2, :4]
        loss = _diou_loss(boxes, exact)
        torch.testing.assert_close(loss, torch.zeros_like(loss), rtol=0, atol=1e-7)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(boxes.grad).all().item())

    def test_diou_penalizes_center_distance_and_stays_finite_for_degenerate_boxes(self):
        predicted = torch.tensor([[38., 36., 46., 44.], [100., 100., 100., 100.]], requires_grad=True)
        target = torch.tensor([[36., 36., 44., 44.], [99., 99., 101., 101.]])
        loss = _diou_loss(predicted, target)
        self.assertGreater(loss[0].item(), 0.0)
        self.assertTrue(torch.isfinite(loss).all().item())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(predicted.grad).all().item())

    def test_bbox_loss_switch_keeps_smooth_l1_default_and_selects_diou(self):
        loc = torch.zeros((1, 4, 4))
        points = torch.zeros((1, 4, 10))
        cls = torch.zeros((1, 4, 2))
        smooth = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="qfl", use_hnm=False)
        diou = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE, cls_loss="qfl", use_hnm=False, bbox_loss="diou")
        self.assertEqual(smooth.bbox_loss, "smooth_l1")
        self.assertEqual(diou.bbox_loss, "diou")
        smooth_losses = smooth((loc, cls, points), [self.target])
        diou_losses = diou((loc, cls, points), [self.target])
        self.assertTrue(all(torch.isfinite(x).item() for x in (*smooth_losses, *diou_losses)))

    def test_qfl_without_hnm_trains_all_non_ignored_negatives_and_skips_ignore(self):
        # neg_pos_ratio=0 时，HNM 应不选任何负样本，而 use_hnm=False 应保留全部非忽略背景。
        loc = torch.zeros((1, 4, 4))
        points = torch.zeros((1, 4, 10))
        cls_hnm = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [0.0, 10.0], [0.0, 2.0]]], requires_grad=True)
        cls_all = cls_hnm.detach().clone().requires_grad_(True)

        with_hnm = MultiBoxLoss(self.priors, 0.35, 0, VARIANCE, cls_loss="qfl", qfl_beta=2.0, use_hnm=True)
        no_hnm = MultiBoxLoss(self.priors, 0.35, 0, VARIANCE, cls_loss="qfl", qfl_beta=2.0, use_hnm=False)
        with_hnm((loc, cls_hnm, points), [self.target])[1].backward()
        no_hnm((loc, cls_all, points), [self.target])[1].backward()

        self.assertEqual(cls_hnm.grad[0, 3].count_nonzero().item(), 0)
        self.assertGreater(cls_all.grad[0, 3, 1].item(), 0.0)
        self.assertEqual(cls_all.grad[0, 2].count_nonzero().item(), 0)

        # 无正样本图像在 use_hnm=False 时也应安全返回 0 损失。
        empty_preds = tuple(torch.ones((1, 4, n), requires_grad=True) for n in (4, 2, 10))
        self.assertEqual([x.item() for x in no_hnm(empty_preds, [self.target[:0]])], [0.0, 0.0, 0.0])

    def test_b3_qfl_warm_start_and_resume_parity(self):
        with TemporaryDirectory() as folder, patch('torch.cuda.is_available', return_value=False):
            torch.set_num_threads(1)
            root = Path(folder)
            for split, count in (('train', 4), ('val', 2)):
                dest = root / split
                (dest / 'images').mkdir(parents=True)
                entries = []
                rng = np.random.default_rng(11)
                for i in range(count):
                    img = rng.integers(0, 256, (70 + i, 103, 3), dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(dest / 'images' / f'{i}.png'), img))
                    face = '30 20 23 26 ' + ' '.join(['38 30 0'] * 5)
                    entries.extend((f'# {i}.png', face))
                (dest / 'label.txt').write_text('\n'.join(entries) + '\n', encoding='utf-8')

            cfg = {**get_config(MOBILENET_V2_035), 'pretrain': False}
            init_weights = root / 'b2_init.pth'
            torch.manual_seed(123)
            torch.save(RetinaFace(cfg).state_dict(), init_weights)

            base = ['--network', MOBILENET_V2_035, '--train-data', str(root / 'train'),
                    '--val-data', str(root / 'val'), '--batch-size', '2', '--num-workers', '0',
                    '--epochs', '2', '--print-freq', '1', '--warmup-epochs', '1',
                    '--learning-rate', '0.0005', '--min-learning-rate', '0.00001',
                    '--cls-loss', 'qfl', '--qfl-beta', '2.0', '--no-hnm', '--assigner', 'atss']

            with self.assertRaises(ValueError):
                train(train_args(base + ['--save-dir', str(root / 'bad'),
                                         '--init-weights', str(init_weights), '--resume']))

            def run(name, *flags):
                log = StringIO()
                with redirect_stdout(log):
                    train(train_args(base + ['--save-dir', str(root / name), *flags]))
                return log.getvalue()

            whole_log = run('whole', '--init-weights', str(init_weights))
            self.assertIn('QFL(beta=2)', whole_log)
            self.assertIn('Warm-start weights loaded', whole_log)
            self.assertIn('LR: 0.00001000', whole_log)
            self.assertIn('LR: 0.00050000', whole_log)

            run('part', '--init-weights', str(init_weights), '--stop-after-epoch', '1')
            run('part', '--resume')

            whole_ckpt = torch.load(root / 'whole' / f'{MOBILENET_V2_035}_checkpoint.ckpt', weights_only=True)
            part_ckpt = torch.load(root / 'part' / f'{MOBILENET_V2_035}_checkpoint.ckpt', weights_only=True)
            self.assertEqual(whole_ckpt['schedule_options']['cls_loss'], 'qfl')
            self.assertEqual(whole_ckpt['schedule_options']['qfl_beta'], 2.0)
            self.assertEqual(whole_ckpt['schedule_options']['use_hnm'], False)
            self.assertEqual(whole_ckpt['schedule_options']['assigner'], 'atss')
            self.assertEqual(whole_ckpt['schedule_options']['atss_topk'], 9)
            torch.testing.assert_close(whole_ckpt['model'], part_ckpt['model'], rtol=0, atol=0)
            torch.testing.assert_close(whole_ckpt['ema'], part_ckpt['ema'], rtol=0, atol=0)
            torch.testing.assert_close(whole_ckpt['optimizer'], part_ckpt['optimizer'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
