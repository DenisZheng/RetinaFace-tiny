# RetinaFace-tiny

[简体中文](README.zh-CN.md) · **English**

A lightweight face detector research and deployment project for **ESP32-S3 / ESP-DL** and **RV1126B / ONNX**. This repository is a fork of [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch), extended with custom S3-Lite architectures, training, INT8 quantization, board measurements and deployment tooling.

## Current ESP32-S3 model

<blockquote>
**Selected model: S3-Lite R1 TQT · 128 × 96 · pure W8A8**

- Model artifact: **138,768 bytes**, 53 EDL2 nodes
- CoreS3, stock ESP-DL 3.3.14, single core, 64 KiB SRAM mode: **21.662 ms median**, 21.671 ms P95
- 134-frame board replay: input CRC 134/134 and nine-output CRC 1,206/1,206 matched the host reference
- MFN128D face-recognition regression: **14/14** decisions matched the baseline
- Historical 120-frame business regression: AP50 **77.76%**, mAP50–95 **39.89%**; at threshold 0.55, 98/194 faces detected with 2 false positives
</blockquote>

R1 TQT is the selected 128 × 96 CoreS3 model. R2 MSE-256 remains an alternative with higher scores on the same historical regression set. The 120-frame set overlaps WIDER Face validation and is not an independent blind test. The board replay validates numerical and pipeline consistency; it is not a complete product acceptance test.

See the [selection and board report](reports/s3_lite_selection_20261216.md) and the [end-to-end reproduction guide](docs/s3_lite_reproduction.md).

## Model comparison

Official WIDER Face validation comparison on the same 3,226 images, with each model using its own documented preprocessing:

| Input | Model | Easy AP | Medium AP | Hard AP |
|---|---|---:|---:|---:|
| 128 × 96 | Official MobileNetV1-0.25 | 27.35% | 14.84% | 6.18% |
| 128 × 96 | **S3-Lite R1** | **55.90%** | **38.96%** | **16.41%** |
| 320 × 320 | Official MobileNetV1-0.25 | **77.83%** | **62.17%** | 27.61% |
| 320 × 320 | S3-Lite R1* | 63.75% | 55.93% | **32.62%** |

*The 320 × 320 S3-Lite row uses weights trained at 128 × 96. It is a cross-resolution compatibility measurement, not a 320 × 320 product result.*

Full protocol and hashes: [machine-readable WIDER Face report](reports/widerface_official_same_size_20261216.json).

## RV1126B / ONNX

The repository includes ONNX export and verification for two output layouts:

- `standard`: three outputs — locations, confidences and landmarks.
- `raw9`: nine raw detection-head outputs for downstream NPU/RKNN pipelines.

Both formats were exported from the R1 weights and checked against PyTorch / ONNX Runtime using a documented tolerance of `atol=2e-5`. **RV1126B compilation, on-device latency and product accuracy are separate validation tasks.** The 320 × 320 export does not establish RV1126B deployment acceptance.

Commands and verification details are in the [reproduction guide](docs/s3_lite_reproduction.md).

## Repository guide

| Path | Description |
|---|---|
| `models/backbones/s3_dp.py` | S3-Lite DPUnit backbone |
| `scripts/train_s3_lite.py` | R0/R1/R2 staged training |
| `scripts/onnx_export.py` | Standard and raw9 ONNX export |
| `scripts/verify_onnx_standard.py`, `verify_onnx_9out.py` | ONNX numerical verification |
| `scripts/quantize_s3_lite.py` | ESP-PPQ quantization workflow |
| `docs/s3_lite_reproduction.md` | Training, export and quantization reproduction |
| `reports/s3_lite_selection_20261216.md` | Selected model and CoreS3 evidence |
| `reports/widerface_official_same_size_20261216.json` | Official same-size comparison data |

The original RetinaFace implementation, its model variants and upstream documentation remain attributed to [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch). This repository's S3-Lite work and embedded deployment reports are additional contributions maintained in this fork.

## License

This repository includes the upstream [MIT License](LICENSE). Check the license and attribution requirements of each upstream dependency and dataset before reuse. Dataset and evaluation permissions are documented separately; the WIDER Face / training data usage scope does not imply unrestricted commercial rights.

## Citation and attribution

- Original detector: [RetinaFace: Single-stage Dense Face Localisation in the Wild](https://arxiv.org/abs/1905.00641)
- Upstream implementation: [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)
- ESP-DL: [espressif/esp-dl](https://github.com/espressif/esp-dl)
