import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import MOBILENET_V2_035, get_config
from layers import PriorBox
from models import RetinaFace
from onnx_inference import RetinaFaceONNXInference
from scripts.check_anchors import _deploy_targets, _train_targets, check_coverage
from scripts.onnx_export import onnx_export
from scripts.quantize_espdl import (
    CalibDataset,
    _collect_input_scale,
    _collect_output_scales,
    build_parser,
    preprocess_camera_bgr,
)
from scripts.verify_onnx_9out import _check_nms, verify
from train import build_lr_scheduler
from utils.box_utils import encode
from utils.dataset import WiderFaceDetection
from utils.espdl import ESPDL_INPUT_SIZES, ESPDL_OUTPUT_NAMES, audit_onnx_graph
from utils.transform import Augmentation, BGR_MEAN, _crop
from utils.validation import _ap50, _match_at_50, evaluate_ap50, validation_loader


class ExperimentBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = get_config(MOBILENET_V2_035)

    def setUp(self):
        torch.manual_seed(42)

    def test_model_and_legacy_contract(self):
        model = RetinaFace(self.cfg).eval()
        self.assertEqual(self.cfg['return_layers'], [6, 13, 17])
        self.assertEqual(len(model.fx.features), 18)
        self.assertFalse(any(isinstance(m, torch.nn.LeakyReLU) for m in model.modules()))
        self.assertTrue(any(isinstance(m, torch.nn.ReLU6) for m in model.fx.modules()))
        self.assertFalse(any(1280 in w.shape for w in model.parameters()))
        with torch.inference_mode():
            features = model.fx(torch.zeros(1, 3, 96, 128))
            self.assertEqual([x.shape[1] for x in features.values()], [16, 32, 112])
            loc, conf, landmarks = model(torch.zeros(1, 3, 320, 320))
            self.assertEqual((loc.shape, conf.shape, landmarks.shape), ((1, 4200, 4), (1, 4200, 2), (1, 4200, 10)))
            torch.testing.assert_close(conf.sum(dim=2), torch.ones(1, 4200))

            legacy_cfg = {**get_config('mobilenetv2'), 'pretrain': False}
            legacy = RetinaFace(legacy_cfg).eval()
            legacy.load_state_dict(legacy.state_dict(), strict=True)
            self.assertEqual(len(legacy.fx.features), 19)
            shape = (97, 129)
            count = len(PriorBox(legacy_cfg, shape).generate_anchors())
            self.assertEqual([tuple(t.shape) for t in legacy(torch.zeros(1, 3, *shape))],
                             [(1, count, c) for c in (4, 2, 10)])

    def test_small_face_threshold_is_opt_in(self):
        boxes = np.array([[4, 4, 12, 12], [32, 32, 38, 38]], dtype=np.float32)
        image = np.zeros((320, 320, 3), dtype=np.uint8)
        aug = Augmentation(320, BGR_MEAN, scale_min_face_size=True)
        self.assertEqual(aug.min_face_size, 8)
        with patch('utils.transform.random.choice', return_value=1.0):
            _, kept, *_ = _crop(image, boxes, np.ones(2), np.zeros((2, 10)), 320, aug.min_face_size)
            _, legacy, *_ = _crop(image, boxes, np.ones(2), np.zeros((2, 10)), 320)
        np.testing.assert_array_equal(kept, boxes[:1])
        np.testing.assert_array_equal(legacy, boxes)

    def test_annotation_loaders_and_anchor_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            train, val = Path(folder) / 'train', Path(folder) / 'val'
            for path in (train, val):
                (path / 'images').mkdir(parents=True)
            face = '8 8 8 8 ' + ' '.join(['10 11 0'] * 5)
            records = []
            image = np.full((320, 320, 3), BGR_MEAN, dtype=np.uint8)
            for i in range(12):
                name = f'{i}.png'
                self.assertTrue(cv2.imwrite(str(train / 'images' / name), image))
                records.extend([f'# {name}', face if i % 2 else face + ' 0'])
            (train / 'label.txt').write_text('\n'.join(records), encoding='utf-8')
            for name in ('empty.png', 'box.png'):
                self.assertTrue(cv2.imwrite(str(val / 'images' / name), image[:96, :128]))
            (val / 'label.txt').write_text('# empty.png\n\n# box.png\n8 8 8 8\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'expected'):
                WiderFaceDetection(val)
            loader = validation_loader(val, 320, 2, 0)
            batch, targets = next(iter(loader))
            self.assertEqual(batch.shape, (2, 3, 320, 320))
            self.assertEqual(batch.count_nonzero().item(), 0)
            self.assertEqual(targets[0].shape, (0, 15))
            self.assertEqual(targets[1][0, 14].item(), -1)
            priors = PriorBox(self.cfg, (320, 320)).generate_anchors()
            loc = torch.zeros(2, len(priors), 4)
            loc[1, :1] = encode(targets[1][:, :4], priors[:1], self.cfg["variance"])
            conf = torch.zeros(2, len(priors), 2)
            conf[1, 0, 1] = 0.9

            class OneDetection:
                def eval(self):
                    return self

                def __call__(self, images):
                    return loc, conf, None

            self.assertEqual(evaluate_ap50(OneDetection(), loader, self.cfg, torch.device('cpu')), 1.0)

            def use_full_crop(choices):
                return 1.0 if isinstance(choices[-1], float) else choices[0]

            with patch('utils.transform.random.choice', side_effect=use_full_crop):
                targets = _train_targets(self.cfg, train, batch_size=4, num_workers=0, num_batches=3)
                check_coverage(targets, self.cfg, 320, 320, True, 0.35)
            targets = _deploy_targets(val, 2, 96, 128, 'stretch')
            check_coverage(targets, self.cfg, 96, 128, False, 0.35)

            calibration = CalibDataset(val / 'images', max_images=1)
            self.assertEqual(calibration[0].shape, (3, 96, 128))
            self.assertTrue(torch.isfinite(calibration[0]).all())
            calibration_fp = CalibDataset(val / 'images', max_images=1, simulate_rgb565=False)
            self.assertEqual(calibration_fp[0][:, 48, 64].count_nonzero().item(), 0)

    def test_ap50_and_learning_rate_resume_math(self):
        truth = torch.tensor([[0., 0., 1., 1.]])
        boxes = torch.tensor([[2., 2., 3., 3.], [0., 0., 1., 1.], [0., 0., 1., 1.]])
        hits = _match_at_50(boxes, truth)
        np.testing.assert_array_equal(hits, [False, True, False])
        self.assertEqual(_ap50(np.array([0.9, 0.8, 0.7]), hits, 1), 0.5)

        def schedule():
            param = torch.nn.Parameter(torch.zeros(1))
            opt = torch.optim.SGD([param], lr=0.01)
            return opt, build_lr_scheduler(opt, [6, 8], 0.1, warmup_epochs=5)

        optimizer, scheduler = schedule()
        rates = []
        for _ in range(3):
            rates.append(optimizer.param_groups[0]['lr'])
            optimizer.step()  # 没有梯度，仅推进 LR 调度器的轮次。
            scheduler.step()
        resumed, resumed_scheduler = schedule()
        resumed.load_state_dict(optimizer.state_dict())
        resumed_scheduler.load_state_dict(scheduler.state_dict())
        for _ in range(6):
            rates.append(resumed.param_groups[0]['lr'])
            resumed.step()
            resumed_scheduler.step()
        np.testing.assert_allclose(rates, [.002, .004, .006, .008, .01, .01, .001, .001, .0001])

    def test_nms_distinguishes_score_ties_from_geometry_errors(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        pt_scores = np.array([0.8, 0.8000001], dtype=np.float32)
        onnx_scores = pt_scores[::-1]
        self.assertFalse(_check_nms('tie', boxes, pt_scores, boxes, onnx_scores, 0.3, 0.4, strict=False))
        with self.assertRaisesRegex(AssertionError, 'own scores'):
            _check_nms('tie', boxes, pt_scores, boxes, onnx_scores, 0.3, 0.4, strict=True)
        moved = boxes.copy()
        moved[1] += 100
        with self.assertRaisesRegex(AssertionError, 'shared scores'):
            _check_nms('geometry', boxes, pt_scores, moved, onnx_scores, 0.3, 0.4, strict=False)

    def test_export_and_verify_both_input_sizes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / 'random.pth'
            torch.save(RetinaFace(self.cfg).state_dict(), weights)
            image_path = root / 'sample.png'
            pixels = np.random.default_rng(17).integers(0, 256, (97, 161, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), pixels))
            for height, width in ESPDL_INPUT_SIZES:
                with self.subTest(hw=(height, width)):
                    path = root / f'{height}x{width}.onnx'
                    onnx_export(SimpleNamespace(
                        network=MOBILENET_V2_035, weights=weights, height=height, width=width,
                        opset=18, output=path, dynamic=False,
                    ))
                    verify(weights, path, height, width, image=image_path)

            inference = RetinaFaceONNXInference(str(path), MOBILENET_V2_035, conf_threshold=0.3)
            detections, original = inference.infer(str(image_path))
            self.assertEqual(detections.shape[1], 15)
            self.assertEqual(original.shape, pixels.shape)
            broken = audit_onnx_graph(path, height, width)
            outputs = list(reversed(broken.graph.output))
            del broken.graph.output[:]
            broken.graph.output.extend(outputs)
            wrong_path = root / 'wrong_order.onnx'
            onnx.save(broken, str(wrong_path))
            with self.assertRaisesRegex(ValueError, 'output names, order or shapes'):
                audit_onnx_graph(wrong_path, height, width)

    def test_legacy_dynamic_onnx_and_quantization_report_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / 'legacy.pth'
            torch.save(RetinaFace({**get_config('mobilenetv2'), 'pretrain': False}).state_dict(), weights)
            path = root / 'legacy.onnx'
            onnx_export(SimpleNamespace(
                network='mobilenetv2', weights=weights, height=96, width=128,
                opset=None, output=path, dynamic=True,
            ))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
            self.assertEqual([o.name for o in session.get_outputs()], ['loc', 'conf', 'landmarks'])
            outputs = session.run(None, {'input': np.zeros((1, 3, 97, 129), dtype=np.float32)})
            count = len(PriorBox(get_config('mobilenetv2'), (97, 129)).generate_anchors())
            self.assertEqual([out.shape for out in outputs], [(1, count, c) for c in (4, 2, 10)])

        config = SimpleNamespace(num_of_bits=8, scale=torch.tensor(0.125), offset=torch.tensor(0.))
        config.dominated_by = config
        outputs = {name: SimpleNamespace(source_op_config=config) for name in ESPDL_OUTPUT_NAMES}
        scales = _collect_output_scales(SimpleNamespace(outputs=outputs))
        self.assertEqual(tuple(scales), ESPDL_OUTPUT_NAMES)
        self.assertEqual(scales['cls_s8'], {'bits': 8, 'scale': 0.125, 'offset': 0.0})

        in_cfg = SimpleNamespace(num_of_bits=8, scale=torch.tensor(2.0), offset=torch.tensor(0.))
        in_cfg.dominated_by = in_cfg
        first_op = SimpleNamespace(config=SimpleNamespace(input_quantization_config=[in_cfg]))
        in_scale = _collect_input_scale(SimpleNamespace(inputs={'input': SimpleNamespace(dest_ops=[first_op])}))
        self.assertEqual(in_scale, {'bits': 8, 'scale': 2.0, 'offset': 0.0, 'exponent': 1})

        args = build_parser().parse_args(['--onnx', 'a.onnx', '--calib-dir', 'c', '--output', 'o.espdl'])
        self.assertEqual(args.calib_steps, 256)
        self.assertEqual(args.calib_algorithm, 'mse')
        self.assertFalse(args.equalization)
        self.assertFalse(args.no_rgb565_sim)

        # 竖图（高200宽100）应按 4:3 等比居中补灰边 128，而不是拉伸填满左右边界。
        portrait = np.full((200, 100, 3), 240, dtype=np.uint8)
        blob = preprocess_camera_bgr(portrait, simulate_rgb565=True)
        self.assertEqual(blob.shape, (3, 96, 128))
        self.assertEqual(blob.dtype, np.float32)
        expected_pad = np.array([128.0, 128.0, 128.0], dtype=np.float32) - np.array(BGR_MEAN, dtype=np.float32)
        np.testing.assert_allclose(blob[:, 48, 0], expected_pad, atol=4.0)
        self.assertGreater(float(blob[0, 48, 64]), 100.0)

        with tempfile.TemporaryDirectory() as folder:
            sub = Path(folder) / '0--Event'
            sub.mkdir(parents=True)
            cv2.imwrite(str(sub / 'sample.jpg'), portrait)
            ds = CalibDataset(Path(folder), max_images=8)
            self.assertEqual(len(ds), 1)
            self.assertEqual(tuple(ds[0].shape), (3, 96, 128))


if __name__ == '__main__':
    unittest.main()
