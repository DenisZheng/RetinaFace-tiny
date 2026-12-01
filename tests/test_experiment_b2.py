from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from config import MOBILENET_V2_035, get_config
from evaluate_widerface import export_predictions, parse_arguments as eval_args
from layers import MultiBoxLoss, PriorBox
from models import RetinaFace
from models.common import SSH
from scripts.check_anchors import check_coverage
from scripts.check_small_face_replay import replay_crop
from train import main as train, parse_args as train_args, train_one_epoch
from utils import transform
from utils.box_utils import MIN_GT_IOU, _force_unique_priors, decode, match
from utils.training import ModelEMA, build_b2_optimizer
from utils.transform import Augmentation, BGR_MEAN
from utils.validation import ValidationResize


VARIANCE = (0.1, 0.2)


class SupervisionTests(unittest.TestCase):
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

    def assert_matches(self, order):
        target = self.target[order]
        loc = torch.full((1, 4, 4), float('nan'))
        conf = torch.full((1, 4), -99, dtype=torch.long)
        points = torch.full((1, 4, 10), float('nan'))
        result = match(0.35, target[:, :4], self.priors, VARIANCE, target[:, 14],
                       target[:, 4:14], loc, conf, points, 0)
        # 两张有效脸争同一 Anchor。IoU=1 的框赢，另一张用 IoU≈.27 的邻居。
        # 重叠的小脸不能覆盖正样本；单独的小脸只产生 Ignore。
        self.assertEqual(conf.tolist(), [[1, 1, -1, 0]])
        torch.testing.assert_close(decode(loc[0, :2], self.priors[:2], VARIANCE), self.target[:2, :4])
        self.assertEqual([order[i] for i in result.gt_indices[:2].tolist()], [0, 1])
        self.assertEqual(result.landmark_mask.tolist(), [True, False, False, False])
        self.assertEqual(loc[0, 2:].count_nonzero().item(), 0)
        self.assertEqual(points[0, 1:].count_nonzero().item(), 0)

    def test_original_annotation_order(self):
        self.assert_matches([0, 1, 2, 3])

    def test_shuffled_annotation_order(self):
        order = torch.randperm(4, generator=torch.Generator().manual_seed(7)).tolist()
        self.assert_matches(order)

    def test_reversed_annotation_order(self):
        self.assert_matches([3, 2, 1, 0])

    def test_conflict_chain_reassigns_the_first_gt_to_keep_both(self):
        iou = torch.tensor([[0.90, 0.80], [0.85, 0.10]])
        assigned = _force_unique_priors(iou, iou.amax(dim=1) >= MIN_GT_IOU)
        self.assertEqual(assigned.tolist(), [1, 0])

    def test_unique_matching_cardinality_matches_exhaustive_oracle(self):
        choices = list(permutations(range(3)))
        for bits in product((False, True), repeat=9):
            eligible_edges = torch.tensor(bits).view(3, 3)
            iou = eligible_edges.float() * torch.tensor([[.9, .8, .7], [.85, .6, .4], [.65, .6, .2]])
            assigned = _force_unique_priors(iou, eligible_edges.any(dim=1))
            pairs = [(gt, anchor) for anchor, gt in enumerate(assigned.tolist()) if gt >= 0]
            expected = max(sum(bits[3 * gt + anchor] for gt, anchor in enumerate(order)) for order in choices)
            self.assertEqual(len(pairs), expected, bits)
            self.assertEqual(len({gt for gt, _ in pairs}), expected)
            self.assertTrue(all(bits[3 * gt + anchor] for gt, anchor in pairs))

    def test_anchor_report_distinguishes_eligible_unmatched_from_all_unmatched(self):
        cfg = get_config(MOBILENET_V2_035)
        boxes = torch.tensor([[2., 2., 6., 6.], [2., 2., 6., 6.], [75., 75., 77., 77.]])
        targets = torch.cat((boxes / torch.tensor([128, 96, 128, 96]), torch.full((3, 11), -1.)), dim=1)
        with redirect_stdout(StringIO()):
            report = check_coverage([targets], cfg, 96, 128, False, 0.35)
        self.assertEqual(report['anchors_per_image'], 504)
        self.assertEqual(report['unmatched_gt'], 2)
        self.assertEqual(report['eligible_unmatched'], 1)

    def test_ignore_has_no_gradients_and_face_without_landmarks_still_trains(self):
        loss = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE)
        loc = torch.ones((1, 4, 4), requires_grad=True)
        cls = torch.tensor([[[0., 0.], [0., 0.], [0., 12.], [0., 1.]]], requires_grad=True)
        points = torch.ones((1, 4, 10), requires_grad=True)
        sum(loss((loc, cls, points), [self.target])).backward()
        self.assertTrue(torch.all(cls.grad[0, :2, 1] < 0))
        self.assertGreater(cls.grad[0, 3, 1].item(), 0)
        for grad in (loc.grad, cls.grad, points.grad):
            self.assertEqual(grad[0, 2].count_nonzero().item(), 0)
        self.assertGreater(loc.grad[0, 1].abs().sum().item(), 0)
        self.assertGreater(points.grad[0, 0].abs().sum().item(), 0)
        self.assertEqual(points.grad[0, 1].count_nonzero().item(), 0)

    def test_tiny_face_at_grid_seam_does_not_ignore_larger_strides(self):
        cfg = get_config(MOBILENET_V2_035)
        priors = PriorBox(cfg, (320, 320)).generate_anchors()
        sides = (priors[:, 2] * 320).round()
        # 3×3 框跨过 8px 网格接缝；另一张有正样本的脸允许本图挖掘负样本。
        boxes = torch.tensor([[158., 158., 161., 161.], [44., 44., 60., 60.]]) / 320
        count = len(priors)
        loc = torch.zeros(1, count, 4)
        conf = torch.zeros(1, count, dtype=torch.long)
        landm = torch.full((2, 10), -1.)
        flags = torch.full((2,), -1.)
        result = match(.35, boxes, priors, VARIANCE, flags, landm, loc, conf, torch.zeros(1, count, 10), 0)
        self.assertLess(result.best_iou[0].item(), MIN_GT_IOU)
        self.assertTrue((result.gt_indices == 1).any())
        ignored_by_size = [int(((conf[0] < 0) & (sides == side)).sum()) for side in (8, 16, 32, 64, 128, 256)]
        self.assertEqual(ignored_by_size, [0, 4, 0, 0, 0, 0])

        # 大框虽然完整覆盖小脸，但仍可作为难负样本收到分类梯度。
        large = torch.where((sides == 256) & (priors[:, 0] == priors[:, 1]) & (priors[:, 0] > .4))[0][0]
        logits = torch.zeros(1, count, 2)
        logits[0, large, 1] = 10
        logits.requires_grad_()
        loss = MultiBoxLoss(priors, .35, 7, VARIANCE)
        target = torch.cat((boxes, landm, flags[:, None]), dim=1)
        loss((loc, logits, torch.zeros(1, count, 10)), [target])[1].backward()
        self.assertGreater(logits.grad[0, large, 1].item(), 0)

    def test_no_positives_does_not_promote_ignore_or_background(self):
        loss = MultiBoxLoss(self.priors, 0.35, 7, VARIANCE)
        for target in (self.target[3:], self.target[:0]):
            with self.subTest(faces=len(target)):
                predictions = tuple(torch.ones((1, 4, n), requires_grad=True) for n in (4, 2, 10))
                losses = loss(predictions, [target])
                self.assertEqual([x.item() for x in losses], [0., 0., 0.])
                sum(losses).backward()
                self.assertTrue(all(x.grad.count_nonzero().item() == 0 for x in predictions))


class GeometryTests(unittest.TestCase):
    def test_b2_keeps_six_pixel_face_without_changing_anchors(self):
        cfg = get_config(MOBILENET_V2_035)
        aug = Augmentation(320, BGR_MEAN, scale_min_face_size=cfg['scale_min_face_size'])
        image = np.zeros((320, 320, 3), dtype=np.uint8)
        target = np.array([[8, 8, 16, 16] + [10., 10.] * 5 + [1.],
                           [32, 32, 38, 38] + [-1.] * 11], dtype=np.float32)

        def choose(values):
            return 1. if isinstance(values[0], float) else values[0]

        with patch('utils.transform.random.choice', side_effect=choose), patch('utils.transform.random.random', return_value=0.1):
            _, normalized = aug(image, target)
        np.testing.assert_allclose(normalized[:, :4] * 320, target[:, :4], atol=1e-5)
        self.assertEqual(cfg['min_sizes'], [[8, 16], [32, 64], [128, 256]])

    def test_fixed_crop_replay_restores_only_the_deleted_face(self):
        image = np.full((320, 320, 3), 60, dtype=np.uint8)
        target = np.array([[60, 80, 90, 100] + [77, 88] * 5 + [1],
                           [33, 44, 39, 48] + [35, 46] * 5 + [1]], dtype=np.float32)

        def choose(values):
            return 1.0 if isinstance(values[0], float) else values[0]

        with patch('utils.transform.random.choice', side_effect=choose), patch('utils.transform.random.random', return_value=0.1):
            pixels, old, full, dropped = replay_crop(transform, image, target, 0)
        self.assertEqual(pixels.shape, (3, 320, 320))
        np.testing.assert_array_equal(dropped, [False, True])
        torch.testing.assert_close(old, full[:1])
        torch.testing.assert_close(full[:, :14] * 320, torch.from_numpy(target[:, :14]))

    def test_oversize_square_crop_pads_mean_and_moves_boxes_and_points(self):
        target = np.array([[5, 5, 15, 15] + [6, 8] * 5 + [1]], dtype=np.float32)
        image = np.full((20, 20, 3), 60, dtype=np.uint8)
        for scale, side, offset in ((1.1, 22, 2), (1.3, 26, 6), (1.5, 30, 10)):
            with self.subTest(scale=scale):
                aug = Augmentation(side, BGR_MEAN, crop_scales=(scale,))
                with patch('utils.transform.random.randrange', side_effect=lambda lo, hi: lo), patch('utils.transform.random.random', return_value=0.1):
                    pixels, transformed = aug(image, target)
                self.assertEqual(pixels.shape, (3, side, side))
                np.testing.assert_array_equal(pixels[:, 0, 0], np.zeros(3))
                np.testing.assert_array_equal(pixels[:, offset, offset], 60 - np.array(BGR_MEAN))
                expected = np.array([5, 5, 15, 15] + [6, 8] * 5) + offset
                np.testing.assert_allclose(transformed[0, :14] * side, expected, atol=1e-5)

    def test_oversize_color_brightness_changes_only_real_pixels(self):
        image = np.full((20, 20, 3), 60, dtype=np.uint8)
        target = np.array([[5, 5, 15, 15] + [6, 8] * 5 + [1]], dtype=np.float32)
        aug = Augmentation(30, BGR_MEAN, crop_scales=(1.5,))
        # 进入先加亮的分支；其他颜色操作和翻转关闭。裁剪左、上各补 10px。
        with patch('utils.transform.random.randrange', side_effect=lambda lo, hi: lo), \
             patch('utils.transform.random.random', side_effect=[.9, .9, .1, .1, .1, .1]), \
             patch('utils.transform.random.uniform', return_value=20):
            pixels, transformed = aug(image, target)
        self.assertEqual(np.count_nonzero(pixels[:, :10, :]), 0)
        self.assertEqual(np.count_nonzero(pixels[:, :, :10]), 0)
        np.testing.assert_array_equal(pixels[:, 10, 10], 80 - np.array(BGR_MEAN))
        np.testing.assert_allclose(transformed[0, :14] * 30, target[0, :14] + 10, atol=1e-5)

    def test_letterbox_rounding_keeps_pixels_boxes_and_points_aligned(self):
        image = np.full((3, 7, 3), 60, dtype=np.uint8)
        target = np.array([[0., 1., 7., 3.] + [3.5, 2.] * 5 + [1.],
                           [0., 1., 7., 3.] + [-1.] * 11], dtype=np.float32)
        pixels, normalized = ValidationResize(8)(image, target)
        self.assertEqual(pixels.shape, (3, 8, 8))
        self.assertEqual(np.count_nonzero(pixels[:, :2]), 0)
        self.assertEqual(np.count_nonzero(pixels[:, 5:]), 0)
        np.testing.assert_array_equal(pixels[:, 2, 0], 60 - np.array(BGR_MEAN))
        np.testing.assert_allclose(normalized[0, :14] * 8, [0, 3, 8, 5] + [4, 4] * 5)
        np.testing.assert_array_equal(normalized[1, 4:], [-1.] * 11)

    def test_ssh_shared_batch_norm_updates_once(self):
        block = SSH(8, 8).train()
        self.assertEqual(block(torch.ones(2, 8, 4, 4)).shape, (2, 8, 4, 4))
        self.assertEqual(block.conv5X5_1[1].num_batches_tracked.item(), 1)


class WiderExportTests(unittest.TestCase):
    def test_fixed_letterbox_writes_original_coordinates_and_shared_nms(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'images' / '0--Event' / 'photo.jpg'
            image.parent.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(image), np.full((3, 7, 3), 60, dtype=np.uint8)))
            (root / 'label.txt').write_text('# 0--Event/photo.jpg\n1 1 4 1\n', encoding='utf-8')
            args = eval_args(['--wider-txt', '--fixed-size', '8', '--dataset-folder', str(root / 'images'),
                              '--save-folder', str(root / 'predictions')])

            def predict(pixels):
                self.assertEqual(tuple(pixels.shape), (1, 3, 8, 8))
                box = [8 / 7, 3., 40 / 7, 4.]
                return torch.tensor([box, box, [1., 0., 6., 1.]]), torch.tensor([0.8, 0.99, 0.95])

            log = StringIO()
            with redirect_stdout(log):
                export_predictions(args, predict, torch.device('cpu'))
                with self.assertRaises(FileExistsError):
                    export_predictions(args, predict, torch.device('cpu'))
            self.assertIn('upscaled=1', log.getvalue())
            lines = (args.save_folder / '0--Event' / 'photo.txt').read_text().splitlines()
            self.assertEqual(lines, ['0--Event/photo.jpg', '1', '1.0000 1.0000 4.0000 1.0000 0.990000'])

    def test_fixed_no_upscale_keeps_geometry_for_both_model_adapters(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'images' / '0--Event' / 'photo.jpg'
            image.parent.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(image), np.full((11, 17, 3), 60, dtype=np.uint8)))
            (root / 'label.txt').write_text('# 0--Event/photo.jpg\n1 2 4 5\n', encoding='utf-8')
            for name, flags in (('retina', []), ('scrfd', ['--scrfd-source', 'SCRFD-tiny'])):
                with self.subTest(model=name):
                    args = eval_args(['--wider-txt', '--fixed-size', '32', '--no-upscale', *flags,
                                      '--dataset-folder', str(root / 'images'), '--save-folder', str(root / name)])

                    def predict(pixels):
                        self.assertEqual(tuple(pixels.shape), (1, 3, 32, 32))
                        self.assertEqual(tuple(torch.nonzero(pixels[0, 0]).amin(dim=0).tolist()), (10, 7))
                        self.assertEqual(tuple(torch.nonzero(pixels[0, 0]).amax(dim=0).tolist()), (20, 23))
                        return torch.tensor([[8., 12., 12., 17.]]), torch.tensor([.9])

                    log = StringIO()
                    with redirect_stdout(log):
                        export_predictions(args, predict, torch.device('cpu'))
                    self.assertIn('upscaled=0', log.getvalue())
                    self.assertIn('would_upscale=1', log.getvalue())
                    lines = (args.save_folder / '0--Event' / 'photo.txt').read_text().splitlines()
                    self.assertEqual(lines[2], '1.0000 2.0000 4.0000 5.0000 0.900000')


class TrainingRecipeTests(unittest.TestCase):
    def test_training_moves_every_target_at_the_batch_boundary(self):
        device = torch.device('cpu')
        transfers = []

        class TrackedTarget(torch.Tensor):
            def to(self, device, *, non_blocking=False):
                transfers.append((device, non_blocking))
                return self.as_subclass(torch.Tensor).to(device, non_blocking=non_blocking)

        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batches = [(torch.ones(2, 1), [torch.ones(1).as_subclass(TrackedTarget) for _ in range(2)])
                   for _ in range(2)]

        def criterion(outputs, targets):
            loss = (outputs - torch.stack(targets)).square().mean()
            return loss, loss * 0, loss * 0

        with redirect_stdout(StringIO()):
            train_one_epoch(model, criterion, optimizer, batches, 0, device, loc_weight=1, epochs=1)
        self.assertEqual(transfers, [(device, True)] * 4)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device required for AMP training')
    def test_cuda_training_keeps_every_batch_on_one_device(self):
        device = torch.device('cuda', torch.cuda.current_device())
        cfg = get_config(MOBILENET_V2_035)
        size = 64
        model = RetinaFace(cfg).to(device)
        priors = PriorBox(cfg, (size, size)).generate_anchors()
        criterion = MultiBoxLoss(priors, 0.35, 7, cfg['variance'], device=device)
        optimizer = build_b2_optimizer(model, 1e-4, .9, 5e-4)
        ema = ModelEMA(model)
        # 用较小的初始倍率，避免随机输入的启动阶段溢出影响设备回归。
        scaler = torch.amp.GradScaler('cuda', init_scale=1.0)
        target = torch.tensor([[.25, .25, .5, .5] + [.375, .375] * 5 + [1.]])
        rng = torch.Generator().manual_seed(7)
        batches = [(torch.rand(2, 3, size, size, generator=rng).pin_memory(),
                    [target.clone().pin_memory() for _ in range(2)]) for _ in range(2)]
        image_devices, loss_devices = [], []

        def observe_input(module, inputs):
            image_devices.append(inputs[0].device)

        def observe_loss(module, inputs):
            outputs, targets = inputs
            self.assertEqual(len(targets), 2)
            self.assertEqual(len(outputs), 3)
            loss_devices.append(tuple(x.device for x in (module.priors, *outputs, *targets)))

        with model.register_forward_pre_hook(observe_input), criterion.register_forward_pre_hook(observe_loss), \
             redirect_stdout(StringIO()):
            train_one_epoch(model, criterion, optimizer, batches, 0, device, cfg['loc_weight'], epochs=1,
                            scaler=scaler, ema=ema, grad_clip=10.0)
        self.assertEqual(image_devices, [device] * 2)
        self.assertEqual(loss_devices, [(device,) * 6] * 2)
        self.assertEqual(ema.updates, 2)

    def test_b2_weight_decay_excludes_bn_and_bias_but_includes_depthwise(self):
        ordinary = torch.nn.Conv2d(2, 2, 1)
        depthwise = torch.nn.Conv2d(2, 2, 3, groups=2, bias=False)
        bn = torch.nn.BatchNorm2d(2)
        opt = build_b2_optimizer(torch.nn.Sequential(ordinary, depthwise, bn), .01, .9, 5e-4)
        decay = {id(p): group['weight_decay'] for group in opt.param_groups for p in group['params']}
        for param in (ordinary.weight, depthwise.weight):
            self.assertEqual(decay[id(param)], 5e-4)
        for param in (ordinary.bias, bn.bias, bn.weight):
            self.assertEqual(decay[id(param)], 0)
        self.assertTrue(all(group['nesterov'] for group in opt.param_groups))

    def test_b2_resume_preserves_lr_ema_bn_and_optimizer_state(self):
        with TemporaryDirectory() as folder, patch('torch.cuda.is_available', return_value=False):
            torch.set_num_threads(1)
            root = Path(folder)
            for split, count in (('train', 4), ('val', 2)):
                dest = root / split
                (dest / 'images').mkdir(parents=True)
                entries = []
                rng = np.random.default_rng(8)
                for i in range(count):
                    img = rng.integers(0, 256, (70 + i, 103, 3), dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(dest / 'images' / f'{i}.png'), img))
                    face = '30 20 23 26 ' + ' '.join(['38 30 0'] * 5)
                    entries.extend((f'# {i}.png', face))
                (dest / 'label.txt').write_text('\n'.join(entries) + '\n', encoding='utf-8')

            base = ['--network', MOBILENET_V2_035, '--train-data', str(root / 'train'),
                    '--val-data', str(root / 'val'), '--batch-size', '2', '--num-workers', '0',
                    '--epochs', '2', '--print-freq', '1', '--warmup-epochs', '1']

            def run(name, *flags):
                log = StringIO()
                with redirect_stdout(log):
                    train(train_args(base + ['--save-dir', str(root / name), *flags]))
                return log.getvalue()

            def read(name, kind, ext='pth'):
                return torch.load(root / name / f'{MOBILENET_V2_035}_{kind}.{ext}', weights_only=True)

            whole = run('whole')
            first = run('resume', '--stop-after-epoch', '1')
            checkpoint = read('resume', 'checkpoint', 'ckpt')
            self.assertIn('LR: 0.00010000', first)
            self.assertIn('LR: 0.01000000', first)
            self.assertEqual(checkpoint['ema']['updates'], 2)
            self.assertFalse((root / 'resume' / f'{MOBILENET_V2_035}_final.pth').exists())
            for key, value in read('resume', 'best').items():
                torch.testing.assert_close(value, checkpoint['ema']['model'][key], rtol=0, atol=0)
            resumed = run('resume', '--resume')
            self.assertIn('LR: 0.00505000', resumed)
            self.assertEqual(whole.count('LR: 0.00010000'), 2)
            self.assertEqual(resumed.count('LR: 0.00010000'), 1)
            original = read('whole', 'checkpoint', 'ckpt')
            continuation = read('resume', 'checkpoint', 'ckpt')
            torch.testing.assert_close(original['model'], continuation['model'], rtol=0, atol=0)
            torch.testing.assert_close(original['ema'], continuation['ema'], rtol=0, atol=0)
            torch.testing.assert_close(original['optimizer'], continuation['optimizer'], rtol=0, atol=0)
            torch.testing.assert_close(read('whole', 'final'), continuation['ema']['model'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
