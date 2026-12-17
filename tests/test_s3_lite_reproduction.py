import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import onnxruntime as ort
import torch

from config import S3_DP_LITE, get_config
from layers import PriorBox
from models import RetinaFace
from onnx_inference import RetinaFaceONNXInference
from scripts import quantize_s3_lite, train_s3_lite
from scripts.onnx_export import onnx_export
from scripts.verify_onnx_9out import verify as verify_9out
from scripts.verify_onnx_standard import verify as verify_standard
from utils.espdl import ESPDL_OUTPUT_NAMES


class S3LiteReproductionTests(unittest.TestCase):
    def test_stage_recipes_match_selected_r1_and_backup_r2(self):
        data = Path('/data/widerface')
        r0 = train_s3_lite.recipe('r0', data, Path('/runs/r0'))
        self.assertIn('s3_dp_lite', r0)
        self.assertIn('250', r0)
        self.assertIn('ce', r0)
        self.assertNotIn('--no-hnm', r0)
        self.assertNotIn('--init-weights', r0)

        r1 = train_s3_lite.recipe('r1', data, Path('/runs/r1'), parent=Path('/runs/r0/s3_dp_lite_best.pth'))
        self.assertIn('50', r1)
        self.assertIn('qfl', r1)
        self.assertIn('--init-weights', r1)
        self.assertNotIn('--no-hnm', r1)

        r2 = train_s3_lite.recipe('r2', data, Path('/runs/r2'), parent=Path('/runs/r1/s3_dp_lite_best.pth'))
        self.assertIn('50', r2)
        self.assertIn('qfl', r2)
        self.assertIn('--no-hnm', r2)
        self.assertIn('--init-weights', r2)

        with self.assertRaises(ValueError):
            train_s3_lite.recipe('r0', data, Path('/runs/r0'), parent=Path('/bad.pth'))
        with self.assertRaises(ValueError):
            train_s3_lite.recipe('r1', data, Path('/runs/r1'), parent=None)

    def test_resolve_parent_validates_completed_stage_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            r0_dir = runs / 'r0'
            r0_dir.mkdir()
            best = r0_dir / train_s3_lite.BEST
            best.write_bytes(b'fake-r0-best')
            digest = hashlib.sha256(b'fake-r0-best').hexdigest()
            (r0_dir / 'completed.json').write_text(
                json.dumps({'stage': 'r0', 'best_sha256': digest}),
                encoding='utf-8',
            )
            parent_path, parent_sha = train_s3_lite.resolve_parent('r1', runs, archived_parent=None)
            self.assertEqual(parent_path, best)
            self.assertEqual(parent_sha, digest)

            best.write_bytes(b'corrupted')
            with self.assertRaises(ValueError):
                train_s3_lite.resolve_parent('r1', runs, archived_parent=None)

    def test_completion_record_reports_archive_match_and_ap50(self):
        with tempfile.TemporaryDirectory() as tmp:
            best = Path(tmp) / train_s3_lite.BEST
            best.write_bytes(b'sample')
            best_sha, rec = train_s3_lite.completion_record('r1', 'parent123', best, best_ap50=0.128736)
            self.assertEqual(rec['best_sha256'], best_sha)
            self.assertEqual(rec['stage'], 'r1')
            self.assertEqual(rec['parent_sha256'], 'parent123')
            self.assertFalse(rec['matches_archive'])
            self.assertAlmostEqual(rec['best_wider_val_128x96_ap50_percent'], 12.8736, places=4)

    def test_rgb_raw_calibration_preprocess_preserves_channel_order_and_range(self):
        bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        bgr[:, :, 0] = 10   # B
        bgr[:, :, 1] = 120  # G
        bgr[:, :, 2] = 240  # R
        out = quantize_s3_lite.preprocess_rgb_raw_128x96(bgr)
        self.assertEqual(out.shape, (3, 96, 128))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0], 240.0)
        np.testing.assert_allclose(out[1], 120.0)
        np.testing.assert_allclose(out[2], 10.0)

    def test_s3_lite_320x320_standard_and_raw9_onnx_export_for_rv1126b(self):
        cfg = {**get_config(S3_DP_LITE), 'pretrain': False}
        model = RetinaFace(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / 's3_lite.pth'
            torch.save(model.state_dict(), weights)
            img_path = root / 'sample.png'
            pixels = np.random.default_rng(7).integers(0, 256, (240, 320, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(img_path), pixels))

            # 1. RV1126B / 通用端侧 320x320 标准 3 输出 ONNX
            std_onnx = root / 's3_lite_320_std.onnx'
            onnx_export(SimpleNamespace(
                network=S3_DP_LITE, weights=weights, height=320, width=320,
                opset=16, format='standard', output=std_onnx, dynamic=False,
            ))
            sess = ort.InferenceSession(str(std_onnx), providers=['CPUExecutionProvider'])
            self.assertEqual([o.name for o in sess.get_outputs()], ['loc', 'conf', 'landmarks'])
            count = len(PriorBox(cfg, (320, 320)).generate_anchors())
            outs = sess.run(None, {'input': np.zeros((1, 3, 320, 320), dtype=np.float32)})
            self.assertEqual([o.shape for o in outs], [(1, count, 4), (1, count, 2), (1, count, 10)])
            dets, orig = RetinaFaceONNXInference(str(std_onnx), S3_DP_LITE, conf_threshold=0.3).infer(str(img_path))
            self.assertEqual(dets.shape[1], 15)
            self.assertEqual(orig.shape, pixels.shape)
            verify_standard(weights, std_onnx, S3_DP_LITE, 320, 320, image=img_path, atol=2e-5)

            # 2. RV1126B / RKNN 320x320 9 原始头 ONNX（以及任意 32 倍数如 640x480）
            raw9_onnx = root / 's3_lite_320_raw9.onnx'
            onnx_export(SimpleNamespace(
                network=S3_DP_LITE, weights=weights, height=320, width=320,
                opset=18, format='raw9', output=raw9_onnx, dynamic=False,
            ))
            sess9 = ort.InferenceSession(str(raw9_onnx), providers=['CPUExecutionProvider'])
            self.assertEqual(tuple(o.name for o in sess9.get_outputs()), ESPDL_OUTPUT_NAMES)
            dets9, _ = RetinaFaceONNXInference(str(raw9_onnx), S3_DP_LITE, conf_threshold=0.3).infer(str(img_path))
            self.assertEqual(dets9.shape[1], 15)
            verify_9out(weights, raw9_onnx, 320, 320, image=img_path, atol=2e-5, network=S3_DP_LITE)


if __name__ == '__main__':
    unittest.main()
