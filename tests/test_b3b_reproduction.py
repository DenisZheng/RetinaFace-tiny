import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import quantize_b3b, train_b3b
from train import parse_args


class B3BReproductionTests(unittest.TestCase):
    def test_stages_use_separate_schedules_and_warm_starts(self):
        data, dest = Path('data'), Path('out')
        for stage, parent, epochs, hnm, loss, peak, floor, warmup in (
            ('b2', None, 250, True, 'ce', 0.01, 1e-4, 5),
            ('b3a', 'b2', 50, True, 'qfl', 5e-4, 1e-5, 1),
            ('b3b', 'b3a', 50, False, 'qfl', 5e-4, 1e-5, 1),
            ('b3b_scratch350', None, 350, False, 'qfl', 5e-4, 1e-5, 1),
        ):
            with self.subTest(stage=stage):
                self.assertEqual(train_b3b.PARENT[stage], parent)
                init = dest / parent / train_b3b.BEST if parent else None
                opts = parse_args(train_b3b.recipe(stage, data, dest / stage, init))
                self.assertEqual((opts.epochs, opts.cls_loss, not opts.no_hnm), (epochs, loss, hnm))
                self.assertEqual((opts.assigner, opts.bbox_loss, opts.qfl_beta), ('fixed', 'smooth_l1', 2))
                self.assertEqual((opts.batch_size, opts.num_workers, opts.lr_schedule), (32, 8, 'linear'))
                self.assertEqual((opts.learning_rate, opts.min_learning_rate, opts.lr_warmup_epochs),
                                 (peak, floor, warmup))
                self.assertEqual(opts.init_weights, str(init) if parent else None)
                self.assertFalse(opts.resume)
                resumed = parse_args(train_b3b.recipe(stage, data, dest / stage, init, resume=True))
                self.assertTrue(resumed.resume)
                self.assertIsNone(resumed.init_weights)

    def test_reject_wrong_parent_incomplete_stage_and_tampering(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            p = runs / 'b3a' / train_b3b.BEST
            p.parent.mkdir()
            p.write_bytes(b'new B3-A')
            with self.assertRaises(ValueError):
                train_b3b.resolve_parent('b3b', runs, p)
            with self.assertRaises(FileNotFoundError):
                train_b3b.resolve_parent('b3b', runs, None)
            digest = train_b3b.sha(p)
            (p.parent / 'completed.json').write_text(json.dumps({'stage': 'b3a', 'best_sha256': digest}))
            self.assertEqual(train_b3b.resolve_parent('b3b', runs, None), (p, digest))
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                train_b3b.resolve_parent('b3b', runs, None)

    def test_preview_neither_trains_nor_creates_output(self):
        with TemporaryDirectory() as tmp, patch.object(train_b3b.train, 'main') as launch:
            data = Path(tmp)
            for name in ('train', 'val'):
                (data / name).mkdir()
                (data / name / 'label.txt').write_bytes(name.encode())
            labels = {name: train_b3b.sha(data / name / 'label.txt') for name in ('train', 'val')}
            args = ['--stage', 'b2', '--data-root', tmp, '--runs', str(data / 'runs')]
            with patch.object(train_b3b, 'LABELS', labels):
                train_b3b.main(args)
                (data / 'train/label.txt').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'WIDER'):
                    train_b3b.main(args + ['--execute'])
            launch.assert_not_called()
            self.assertFalse((data / 'runs').exists())

    def test_scratch_completion_uses_best_checkpoint_hash_and_ap50_threshold(self):
        with TemporaryDirectory() as tmp:
            best = Path(tmp) / 'best.pth'
            best.write_bytes(b'350-epoch scratch EMA')
            digest, record = train_b3b.completion_record('b3b_scratch350', None, best, 0.361124)
            self.assertEqual(record['stage'], 'b3b_scratch350')
            self.assertEqual(record['best_sha256'], train_b3b.sha(best))
            self.assertIsNone(record['parent_sha256'])
            self.assertEqual(record['best_validation_ap50_percent'], 36.1124)
            self.assertTrue(record['meets_b3b_internal_ap50_reference'])
            self.assertEqual(record['b3b_reference_pth_sha256'], train_b3b.ARCHIVE['b3b'])
            self.assertEqual(digest, record['best_sha256'])
            _, below = train_b3b.completion_record('b3b_scratch350', None, best, 0.361123)
            self.assertFalse(below['meets_b3b_internal_ap50_reference'])
            with self.assertRaisesRegex(ValueError, 'AP50'):
                train_b3b.completion_record('b3b_scratch350', None, best)

    def test_ppq_permutations_keep_tensor_identity_and_links(self):
        order = json.loads((quantize_b3b.ROOT / 'scripts/b3b_variable_order.json').read_text())
        variables = {k: SimpleNamespace(_name=k, name=k, is_parameter=True, dest_ops=[1], source_op=None)
                     for k in reversed(order)}
        constants = [variables[f'PPQ_Variable_{i}'] for i in reversed(range(70))]
        ops = [SimpleNamespace(type='Clip', inputs=[None, constants[i + 36], constants[i]]) for i in range(34)]
        ops.extend(SimpleNamespace(type='Resize', inputs=[None, None, constants[i]]) for i in (34, 35))
        graph = SimpleNamespace(variables=variables, operations=dict(enumerate(ops)))
        quantize_b3b.restore_variable_order(graph)
        self.assertEqual(list(variables), order)
        for i, obj in enumerate(constants):
            self.assertIs(variables[f'PPQ_Variable_{i}'], obj)
            self.assertEqual(obj._name, f'PPQ_Variable_{i}')
        variables.pop('input')
        with self.assertRaises(ValueError):
            quantize_b3b.restore_variable_order(graph)

    def test_reference_input_is_not_silently_replaced(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'other.onnx'
            source.write_bytes(b'wrong model')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                quantize_b3b.quantize(source, folder, folder / 'output')
            self.assertFalse((folder / 'output').exists())
            with self.assertRaises(FileExistsError):
                quantize_b3b.quantize(source, folder, folder)


if __name__ == '__main__':
    unittest.main()
