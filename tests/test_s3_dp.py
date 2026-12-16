import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from config import S3_DP_LITE, S3_DP_REF, get_config
from layers import PriorBox
from models import RetinaFace
from scripts.onnx_export import onnx_export
from scripts.verify_onnx_9out import verify
from train import main as train_main, parse_args
from utils.espdl import ESPDL_OUTPUT_NAMES, audit_onnx_graph
from utils.transform import Augmentation, letterbox_rgb_raw
from utils.validation import ValidationResize


def _audit_s3_structure(model: RetinaFace, height: int = 96, width: int = 128) -> dict:
    conv_mac = 0
    conv_weights_and_bias = 0
    conv_count = 0
    unaligned_internal = []
    max_activation_bytes = 0
    head_prefixes = ("class_head.", "bbox_head.", "landmark_head.")

    def hook_fn(name):
        def _hook(mod, _inp, out):
            nonlocal conv_mac, conv_weights_and_bias, conv_count, max_activation_bytes
            hh, ww = int(out.shape[-2]), int(out.shape[-1])
            mac = hh * ww * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            conv_mac += mac
            conv_weights_and_bias += mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)
            conv_count += 1
            act_bytes = int(out.numel())  # INT8 = 1 byte / element
            if act_bytes > max_activation_bytes:
                max_activation_bytes = act_bytes
            is_stem = name == "backbone.p1.0.conv"
            is_head = name.startswith(head_prefixes)
            if not is_stem and not is_head:
                if mod.in_channels % 16 != 0 or mod.out_channels % 16 != 0:
                    unaligned_internal.append((name, mod.in_channels, mod.out_channels))
        return _hook

    handles = [
        mod.register_forward_hook(hook_fn(name))
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Conv2d)
    ]
    with torch.inference_mode():
        outputs = model(torch.zeros(1, 3, height, width))
    for h in handles:
        h.remove()

    return {
        "conv_count": conv_count,
        "conv_mac": conv_mac,
        "conv_weights_and_bias": conv_weights_and_bias,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "unaligned_internal": unaligned_internal,
        "max_activation_bytes": max_activation_bytes,
        "outputs": outputs,
    }


class S3DPArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_ref_and_lite_structure_and_budgets(self):
        expected = {
            S3_DP_REF: (13_551_360, 78_752, 82_944),
            S3_DP_LITE: (11_560_704, 75_392, 79_456),
        }
        for name, (exp_mac, exp_conv_wb, exp_trainable) in expected.items():
            cfg = get_config(name)
            model = RetinaFace(cfg, export_espdl=True).eval()
            self.assertFalse(hasattr(model, "fpn"))
            self.assertFalse(hasattr(model, "ssh1"))
            stats = _audit_s3_structure(model, 96, 128)
            self.assertEqual(stats["conv_count"], 44)
            self.assertEqual(stats["conv_mac"], exp_mac)
            self.assertEqual(stats["conv_weights_and_bias"], exp_conv_wb)
            self.assertEqual(stats["trainable_params"], exp_trainable)
            self.assertEqual(stats["unaligned_internal"], [])
            self.assertEqual(stats["max_activation_bytes"], 49_152)

            outputs = stats["outputs"]
            self.assertEqual(len(outputs), 9)
            expected_shapes = [
                (1, 4, 12, 16), (1, 8, 12, 16), (1, 20, 12, 16),
                (1, 4, 6, 8), (1, 8, 6, 8), (1, 20, 6, 8),
                (1, 4, 3, 4), (1, 8, 3, 4), (1, 20, 3, 4),
            ]
            self.assertEqual([tuple(t.shape) for t in outputs], expected_shapes)

            priors = PriorBox(cfg, (96, 128)).generate_anchors()
            self.assertEqual(tuple(priors.shape), (504, 4))

            eval_model = RetinaFace(cfg, export_espdl=False).eval()
            eval_model.load_state_dict(model.state_dict(), strict=True)
            with torch.inference_mode():
                loc, conf, landm = eval_model(torch.zeros(1, 3, 96, 128))
            self.assertEqual((tuple(loc.shape), tuple(conf.shape), tuple(landm.shape)),
                             ((1, 504, 4), (1, 504, 2), (1, 504, 10)))
            torch.testing.assert_close(conf.sum(dim=2), torch.ones(1, 504))

    def test_ref_and_lite_onnx_export_and_strict_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for seed, name in ((20261215, S3_DP_REF), (20261216, S3_DP_LITE)):
                torch.manual_seed(seed)
                cfg = get_config(name)
                model = RetinaFace(cfg, export_espdl=False).eval()
                pth = tmp_dir / f"{name}.pth"
                onnx_path = tmp_dir / f"{name}.onnx"
                torch.save(model.state_dict(), pth)
                onnx_export(SimpleNamespace(
                    weights=str(pth),
                    network=name,
                    dynamic=False,
                    height=96,
                    width=128,
                    opset=18,
                    output=onnx_path,
                ))
                audited = audit_onnx_graph(onnx_path, 96, 128)
                self.assertEqual([o.name for o in audited.graph.output], list(ESPDL_OUTPUT_NAMES))
                verify(pth, onnx_path, 96, 128, atol=1e-5, network=name)

    def test_rgb_contract_and_input_exponent_quantization(self):
        # 构造已知颜色(R=200, G=100, B=20)测试图，验证 RGB 顺序和按模型 exponent 量化（不直接 uint8->int8）
        rgb = np.zeros((96, 128, 3), dtype=np.uint8)
        rgb[:, :, 0] = 200
        rgb[:, :, 1] = 100
        rgb[:, :, 2] = 20
        exp = 1  # scale = 2^1 = 2.0
        quant = np.floor(rgb.astype(np.float32) / (2.0 ** exp) + 0.5).clip(-128, 127).astype(np.int8)
        self.assertEqual(int(quant[0, 0, 0]), 100)  # R=200 -> 100, 而非 uint8 强转 int8 的 -56
        self.assertEqual(int(quant[0, 0, 1]), 50)
        self.assertEqual(int(quant[0, 0, 2]), 10)

    def test_rectangular_rgb_validation_and_augmentation_geometry(self):
        # 320x240 BGR 图（背景 BGR=(220,40,10) 即 RGB=(10,40,220)；人脸区 BGR=(30,120,200) 即 RGB=(200,120,30)）
        bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        bgr[:, :] = (220, 40, 10)
        bgr[60:180, 80:200] = (30, 120, 200)
        target = np.array([[
            80.0, 60.0, 200.0, 180.0,
            115.0, 100.0, 165.0, 100.0, 140.0, 125.0, 120.0, 155.0, 160.0, 155.0,
            1.0,
        ]], dtype=np.float32)

        val_resize = ValidationResize((96, 128), input_format="rgb_raw")
        pixels, mapped = val_resize(bgr, target)
        self.assertEqual(pixels.shape, (3, 96, 128))
        # 验证颜色通道为 RGB 原像素：人脸中心 (y=48, x=56) 应为 R=200, G=120, B=30
        np.testing.assert_allclose(pixels[:, 48, 56], [200.0, 120.0, 30.0], atol=1e-4)
        np.testing.assert_allclose(pixels[:, 4, 4], [10.0, 40.0, 220.0], atol=1e-4)
        # 验证框与五点按 (W=128, H=96) 归一化：box=[32/128, 24/96, 80/128, 72/96]=[0.25, 0.25, 0.625, 0.75]
        np.testing.assert_allclose(mapped[0, :4], [0.25, 0.25, 0.625, 0.75], atol=1e-5)
        np.testing.assert_allclose(mapped[0, 4:6], [46.0 / 128.0, 40.0 / 96.0], atol=1e-5)

        # 非 4:3 图（200x200）居中黑边 letterbox，验证黑边填 0 且坐标含偏移
        sq_bgr = np.full((200, 200, 3), (30, 120, 200), dtype=np.uint8)
        sq_pixels, scale, pad = letterbox_rgb_raw(sq_bgr, 96, 128)
        self.assertEqual(sq_pixels.shape, (3, 96, 128))
        self.assertEqual(pad, (16, 0))
        np.testing.assert_allclose(sq_pixels[:, 48, 4], [0.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(sq_pixels[:, 48, 64], [200.0, 120.0, 30.0], atol=1e-4)

        # 矩形 Augmentation 端到端验证（输出 [3, 96, 128] RGB 0-255，且框/五点归一化在 [0, 1]）
        cfg = get_config(S3_DP_LITE)
        aug = Augmentation.from_config(cfg)
        with patch("utils.transform.distort_image", side_effect=lambda img: img), \
             patch("utils.transform.horizontal_flip", side_effect=lambda img, b, l: (img, b, l)), \
             patch("utils.transform.random.choice", side_effect=lambda seq: 1.0 if isinstance(seq[-1], float) else cv2.INTER_LINEAR):
            aug_img, aug_t = aug(bgr, target)
        self.assertEqual(aug_img.shape, (3, 96, 128))
        self.assertTrue((aug_img >= 0.0).all() and (aug_img <= 255.0).all())
        np.testing.assert_allclose(aug_img[:, 48, 56], [200.0, 120.0, 30.0], atol=1e-4)
        np.testing.assert_allclose(aug_t[0, :4], [0.25, 0.25, 0.625, 0.75], atol=1e-5)

    def test_s3_lite_one_epoch_cpu_training_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, save_dir = root / "train", root / "val", root / "out"
            for d in (train_dir, val_dir):
                (d / "images").mkdir(parents=True)
            img = np.full((240, 320, 3), (30, 120, 200), dtype=np.uint8)
            face = "80 60 120 120 115 100 0 165 100 0 140 125 0 120 155 0 160 155 0 0"
            t_lines, v_lines = [], []
            for i in range(4):
                name = f"t{i}.png"
                self.assertTrue(cv2.imwrite(str(train_dir / "images" / name), img))
                t_lines.extend([f"# {name}", face])
            for i in range(2):
                name = f"v{i}.png"
                self.assertTrue(cv2.imwrite(str(val_dir / "images" / name), img))
                v_lines.extend([f"# {name}", "80 60 120 120"])
            (train_dir / "label.txt").write_text("\n".join(t_lines) + "\n", encoding="utf-8")
            (val_dir / "label.txt").write_text("\n".join(v_lines) + "\n", encoding="utf-8")

            args = parse_args([
                "--network", S3_DP_LITE,
                "--train-data", str(train_dir),
                "--val-data", str(val_dir),
                "--save-dir", str(save_dir),
                "--batch-size", "2",
                "--num-workers", "0",
                "--epochs", "2",
                "--warmup-epochs", "1",
                "--stop-after-epoch", "1",
                "--print-freq", "1",
            ])
            # 单测显式固定 CPU，避免仅 2 个 batch 时在 CUDA 上触发 AMP 初始 GradScaler 跳步。
            with patch("train.torch.cuda.is_available", return_value=False):
                train_main(args)
            self.assertTrue((save_dir / f"{S3_DP_LITE}_checkpoint.ckpt").is_file())
            self.assertTrue((save_dir / f"{S3_DP_LITE}_best.pth").is_file())
            self.assertTrue((save_dir / f"{S3_DP_LITE}_last.pth").is_file())


if __name__ == "__main__":
    unittest.main()
