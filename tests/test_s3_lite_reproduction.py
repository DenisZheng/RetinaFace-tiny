import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import quantize_s3_lite, train_s3_lite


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


if __name__ == '__main__':
    unittest.main()
