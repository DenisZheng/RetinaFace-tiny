# RetinaFace-tiny

**简体中文** · [English](README.md)

面向 **ESP32-S3 / ESP-DL** 与 **RV1126B / ONNX** 的轻量人脸检测训练和部署项目。本仓库 Fork 自 [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)，在上游 RetinaFace 实现基础上增加了 S3-Lite 自定义网络、训练流程、INT8 量化、开发板实测及部署工具。

## ESP32-S3 当前主选模型

**S3-Lite R1 TQT · 128 × 96 · 纯 W8A8**

| 指标 | 实测结果 |
|---|---:|
| 模型大小 | **138,768 字节** |
| EDL2 节点 | 53 |
| CoreS3 单核、stock ESP-DL 3.3.14、64 KiB SRAM 模式中位耗时 | **21.662 ms** |
| P95 耗时 | 21.671 ms |
| 134 帧实板回放输入 CRC | 134/134 一致 |
| 九路输出 CRC | 1,206/1,206 一致 |
| MFN128D 人脸识别回归 | **14/14** 与基线一致 |
| 历史 120 帧业务集 AP50 / mAP50–95 | **77.76% / 39.89%** |
| 阈值 0.55 命中 | 98/194，FP=2 |

R1 TQT 是当前 128 × 96 CoreS3 主选模型。R2 MSE-256 保留为备选，在同一历史回归集上的 AP 指标更高。120 帧回归集与 WIDER Face 验证集存在重合，不能代替独立盲测；实板回放证明数值和管线一致性，也不等于完整产品验收。

详细依据见[模型选型与 CoreS3 实板报告](reports/s3_lite_selection_20261216.md)及[端到端复现手册](docs/s3_lite_reproduction.md)。

## 与官方 RetinaFace 基线对比

在相同的 3,226 张 WIDER Face 验证图片上比较，各模型遵循各自的预处理约定：

| 输入尺寸 | 模型 | Easy AP | Medium AP | Hard AP |
|---|---|---:|---:|---:|
| 128 × 96 | 官方 MobileNetV1-0.25 | 27.35% | 14.84% | 6.18% |
| 128 × 96 | **S3-Lite R1** | **55.90%** | **38.96%** | **16.41%** |
| 320 × 320 | 官方 MobileNetV1-0.25 | **77.83%** | **62.17%** | 27.61% |
| 320 × 320 | S3-Lite R1* | 63.75% | 55.93% | **32.62%** |

*320 × 320 的 S3-Lite 结果直接使用 128 × 96 训练权重，是跨分辨率兼容性测试，不代表 320 × 320 产品精度。*

完整评估协议、权重和标注哈希见[机器可读报告](reports/widerface_official_same_size_20261216.json)。

## RV1126B / ONNX 导出

仓库提供两种 ONNX 输出格式：

- `standard`：三个输出，分别为人脸框、置信度和五点关键点。
- `raw9`：九路原始检测头输出，便于后续 NPU / RKNN 管线处理。

两种格式均已使用 R1 权重完成导出，并通过 PyTorch / ONNX Runtime 数值对拍，实测容差为 `atol=2e-5`。**RV1126B 的模型编译、板端速度和产品精度仍需单独验证**；完成 320 × 320 ONNX 导出不代表 RV1126B 部署验收完成。

命令与验证细节见[复现手册](docs/s3_lite_reproduction.md)。

## 目录说明

| 路径 | 内容 |
|---|---|
| `models/backbones/s3_dp.py` | S3-Lite DPUnit 主干网络 |
| `scripts/train_s3_lite.py` | R0/R1/R2 分阶段训练 |
| `scripts/onnx_export.py` | standard / raw9 ONNX 导出 |
| `scripts/verify_onnx_standard.py`、`verify_onnx_9out.py` | ONNX 数值验证 |
| `scripts/quantize_s3_lite.py` | ESP-PPQ 量化流程 |
| `docs/s3_lite_reproduction.md` | 训练、导出与量化复现手册 |
| `reports/s3_lite_selection_20261216.md` | 主选模型和 CoreS3 实测证据 |
| `reports/widerface_official_same_size_20261216.json` | 官方基线同尺寸对比数据 |

上游 RetinaFace 实现、模型变体及原始说明归属于 [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)。本 Fork 额外维护 S3-Lite 研发成果和嵌入式部署报告。

## 许可证

本仓库包含上游 [MIT License](LICENSE)。复用时还需分别核对上游依赖和数据集的许可及署名要求。数据集和评估数据的使用范围另有记录；WIDER Face 或训练数据的研究使用范围不代表获得不受限制的商业授权。

## 论文与上游致谢

- 原始检测器：[RetinaFace: Single-stage Dense Face Localisation in the Wild](https://arxiv.org/abs/1905.00641)
- 上游实现：[yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)
- ESP-DL：[espressif/esp-dl](https://github.com/espressif/esp-dl)
