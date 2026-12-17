# CoreS3 S3-Lite（S4=48）：从训练、导出到纯 W8A8 量化的完整复现手册

**本手册用于端到端复现 CoreS3 新一版 128×96 主选人脸检测模型 `S3-Lite R1 TQT`（`s3_dp_lite`，纯 W8A8，138,768 字节，53 节点，CoreS3 64 KiB 单核 21.662 ms，134 帧实板 MFN128D 14/14 一致）。**

| 目标 | 从哪一节开始 | 怎么判断成功 |
|---|---|---|
| **从归档 ONNX 重做量化** | 第 4 节（`s3_dp_lite_r1_128x96.onnx` + 256 张原图） | 通过 70 算子纯 W8A8 审计；EDL2 与冻结交付件 `semantic_equal=True`；120 帧 AP50 `77.76%`、mAP50–95 `39.89%` |
| **从归档权重重新导出 CoreS3 128×96 ONNX** | 第 3 节（`s3_dp_lite_r1_best.pth`） | 九输出静态图体检、输入输出数值对拍通过；R1 代表性输入最大差 `8.34e-6`，高对比度单图例外见正文 |
| **从归档权重验证 RV1126B 320×320 ONNX** | 第 3.1 节（R1 `s3_dp_lite_r1_best.pth`） | `standard` 与 `raw9` 均成功导出；PyTorch/ORT 对拍通过，单图最大输出差按已记录 `atol=2e-5` 核验；这不代表目标芯片精度验收 |
| **从零完整重训练** | 第 2 节（`r0` 250 轮 → `r1` 50 轮） | 产出最佳 EMA `s3_dp_lite_best.pth`，通过第 3–4 节导出与量化并重新评估 120 帧/独立盲测集 |

- 架构设计背景：[s3_retinaface_architecture_retraining_plan.md](s3_retinaface_architecture_retraining_plan.md)
- 选型与 CoreS3 134 帧实板报告：[../reports/s3_lite_selection_20261216.md](../reports/s3_lite_selection_20261216.md)
- POC 冻结交付与验收目录：`../espressif/espdl_poc/experiments/retinaface_s3_lite/`（含 `README.md`、`REPRODUCE.md`、`quantize_reproduce.py`、`evaluate.py`）

---

## 1. 固定代码、数据与训练环境

1. **源码：** 本仓库 `main` 分支，核心实现见 [models/backbones/s3_dp.py](../models/backbones/s3_dp.py)、[config.py](../config.py)（`S3_DP_LITE`）、[train.py](../train.py)、[utils/transform.py](../utils/transform.py)、[scripts/train_s3_lite.py](../scripts/train_s3_lite.py)、[scripts/onnx_export.py](../scripts/onnx_export.py)、[scripts/verify_onnx_9out.py](../scripts/verify_onnx_9out.py)、[scripts/verify_onnx_standard.py](../scripts/verify_onnx_standard.py)、[scripts/quantize_s3_lite.py](../scripts/quantize_s3_lite.py)。同尺寸官方对比脚本为 [scripts/compare_widerface_sizes.py](../scripts/compare_widerface_sizes.py)，完整数据见[机器可读报告](../reports/widerface_official_same_size_20261216.json)。
2. **训练容器：** 在独立 Linux GPU 宿主机上按 [Docker 流程](retinaface_mv2_0_35_docker.md) 从 [Dockerfile.train](../Dockerfile.train) 构建训练镜像（PyTorch `2.4.1+cu121`、CUDA `12.1`、NumPy `1.26.4`、OpenCV `4.10.0.84`、ONNX `1.16.2`、ORT `1.19.2`）。
3. **WIDER Face 数据集：** 数据根目录下需包含 `train/{label.txt,images/}` 与 `val/{label.txt,images/}`，使用原始 WIDER 标注与图像，不重排不转码：

| 标注文件 | 图像数 | `label.txt` SHA-256 |
|---|---:|---|
| `train/label.txt` | 12,880 | `9845b2a68e42dc015de6045d752f5337419c82c890fc92500e9e6390081515e6` |
| `val/label.txt` | 3,226 | `4d42a89243b0f03135dcfbded8a1f81022ab919377b1a88011d6bdce13077c00` |

4. **共同训练与架构配置（`S3_DP_LITE`）：**
   - 主干与 Neck：SCRFD 式 DPUnit，通道 `(3, 16, 48, 64, 64, 64)`，全部内部卷积 16 通道对齐，最大单张 INT8 输出激活 48 KiB，11.561M MAC。
   - 输入契约：`128×96`（`H=96, W=128`）**RGB 原像素（0–255，不减均值、不除 255）**，4:3 等比裁剪与补边；504 个 RetinaFace Anchor（S8/S16/S32、`min_sizes=[[8,16],[32,64],[128,256]]`、`variance=[0.1,0.2]`）。
   - 优化器与通用参数：种子 `42`，`batch_size=32`，`num_workers=8`，`drop_last=True`（402 批/轮），SGD + Nesterov（`momentum=0.9, weight_decay=5e-4`，BN/bias 不衰减），按批线性预热与衰减，AMP，梯度裁剪 `10`，EMA（`decay=0.9999, tau=2000`），固定 IoU 匹配（0.35），Smooth L1 框回归。

| 阶段 | 初值 | 轮数 | 分类损失 / HNM | 学习率（峰值 → 下限） | 预热 | 历史最佳 WIDER val 128×96 内部 AP50 | 归档 `s3_dp_lite_best.pth` SHA-256 |
|---|---|---:|---|---|---:|---:|---|
| **R0** | 随机初始化（`pretrain=False`） | 250 | CE / 7:1 | `0.01 → 0.0001` | 5 | 12.4003%（epoch 247） | `f421ebb9e5a20075ed07880e81f756db34afa1c8a8a0b67c25c221314e2bd9a8` |
| **R1（主选父权重）** | R0 最佳 EMA | 50 | QFL β=2 / 7:1 | `0.0005 → 0.00001` | 1 | 12.8736% | `1948563dcb02c0f976cd09171284e9ad3d15c5acad32f943e623960fcce4f504` |
| R2（备选父权重） | R1 最佳 EMA | 50 | QFL β=2 / 关闭 | `0.0005 → 0.00001` | 1 | 12.9838% | `11c0216c065edcef019a5cf8ced4ad61fd208e557a8e790752948013e012adea` |

---

## 2. 分阶段训练（Linux 训练容器内）

在仓库根目录执行。先不加 `--execute` 预检配方与标注哈希，确认输出 `S3_LITE_RECIPE` 后再加 `--execute` 启动正式训练：

```bash
set -euo pipefail
DATA=/data/datasets/widerface
RUNS=/workspace/espdl_out/s3-lite-run-01

# 1. 预检 R0 配方（不写盘、不启训）
python scripts/train_s3_lite.py --stage r0 --data-root "$DATA" --runs "$RUNS"

# 2. 启动 R0 (250 轮) -> R1 (50 轮，主选)
mkdir -p "$RUNS"
for stage in r0 r1; do
    python -u scripts/train_s3_lite.py --stage "$stage" --data-root "$DATA" --runs "$RUNS" --execute \
        2>&1 | tee "$RUNS/$stage.log"
done

# 3. 可选：如需备选 R2 (QFL + no-HNM)，在 R1 完成后继续
# python -u scripts/train_s3_lite.py --stage r2 --data-root "$DATA" --runs "$RUNS" --execute \
#     2>&1 | tee "$RUNS/r2.log"
```

- **仅重训 R1（从归档 R0 最佳权重热启动）：** 挂入归档 R0 `s3_dp_lite_best.pth` 并使用 `--archived-parent`（入口会严格核对 SHA-256）：

```bash
python -u scripts/train_s3_lite.py --stage r1 --data-root "$DATA" \
    --runs /workspace/espdl_out/s3-lite-r1-only \
    --archived-parent /init/s3_dp_lite_r0_e250_best.pth --execute
```

- **中断恢复：** 保留原 `--stage`、`--data-root`、`--runs`（以及原有的 `--archived-parent`），追加 `--resume --execute`；入口会核对 `recipe.json` 无变更后从 checkpoint 续训。
- **注意：** WIDER val 全量 128×96 内部 AP50（~12.4%–13.0%）仅用于同尺寸训练内选轮，不等于 120 帧业务回归 AP50（~77.8%–80.1%）。

---

## 3. 导出 128×96 静态九输出 ONNX 与严格对拍

仍在训练容器的仓库根目录执行（使用新训练的 `$RUNS/r1/s3_dp_lite_best.pth` 或归档 R1 权重）：

```bash
set -euo pipefail
PTH="$RUNS/r1/s3_dp_lite_best.pth"
EXPORT="$RUNS/export"
mkdir -p "$EXPORT"
ONNX="$EXPORT/s3_dp_lite_r1_128x96.onnx"

python scripts/onnx_export.py --network s3_dp_lite --weights "$PTH" \
    --output "$ONNX" --height 96 --width 128 --opset 18

python scripts/verify_onnx_9out.py --network s3_dp_lite --weights "$PTH" --onnx "$ONNX" \
    --height 96 --width 128 --atol 1e-5 --strict-nms

sha256sum "$PTH" "$ONNX"
```

验收条件：必须输出 `[ALL PASSED]` 且 `identical NMS choices`。归档 R1 ONNX SHA-256 为 `121ade5da8d3bc624453a6d1e217056a77e818445f083ac6e8ba7b569ca26595`（随机 0–255 输入 `bbox/cls/landm` 最大绝对差分别为 `5.84e-6 / 3.73e-7 / 6.68e-6`，业务第 15 帧最大绝对差 `8.34e-6`，均 ≤ `1e-5`；注：在部分高对比度原图如 `0_Parade_Parade_0_364.jpg` 上，0–255 原像素 Conv+BN 折叠浮点舍入可在 1/2016 个 bbox 元素上达 `1.41e-5`，远小于 INT8 步长 `0.0625`）。

---

## 3.1 RV1126B 通用 ONNX：真实 R1 权重导出 320×320

RV1126B 项目输入为 320×320。当前 `onnx_export.py` 支持标准三输出 `loc/conf/landmarks` 和适用于 RKNN/NPU 的 `raw9` 九头格式。以下命令使用归档真实 R1 PTH；输入契约为 RGB 原像素 0–255，不减均值、不除以 255。

```bash
set -euo pipefail
PTH=../espressif/espdl_poc/experiments/retinaface_s3_lite/source/s3_dp_lite_r1_best.pth
IMAGE=/path/to/0_Parade_Parade_0_364.jpg

python scripts/onnx_export.py --network s3_dp_lite --weights "$PTH" \
    --height 320 --width 320 --format standard --output /tmp/s3_lite_r1_320_standard.onnx
python scripts/verify_onnx_standard.py --network s3_dp_lite --weights "$PTH" \
    --onnx /tmp/s3_lite_r1_320_standard.onnx --height 320 --width 320 \
    --image "$IMAGE" --atol 2e-5

python scripts/onnx_export.py --network s3_dp_lite --weights "$PTH" \
    --height 320 --width 320 --format raw9 --output /tmp/s3_lite_r1_320_raw9.onnx
python scripts/verify_onnx_9out.py --network s3_dp_lite --weights "$PTH" \
    --onnx /tmp/s3_lite_r1_320_raw9.onnx --height 320 --width 320 \
    --image "$IMAGE" --atol 2e-5
```

**已实测：** 两种 ONNX 均由真实 R1 权重导出，随机输入和 `0_Parade_Parade_0_364.jpg` 的 PyTorch/ORT 原始输出及解码框、关键点对拍通过；两次图像测试均选择相同 NMS Anchor。随机输入最大绝对差为 bbox/conf/landmarks=`6.020e-6 / 7.153e-7 / 6.199e-6`；该图片最大差为 `1.013279e-5 / 3.576e-7 / 1.508e-5`。因此该真实图片按 `atol=1e-5` 会在一个 bbox 元素失败，按 `2e-5` 通过；详情和两个 ONNX 的 SHA-256 见[同尺寸报告](../reports/widerface_official_same_size_20261216.json)。

**精度边界：** R1 是按 128×96 训练的权重，导出为 320×320 只证明通用 ONNX 可以运行、且 ONNX 与 PyTorch 输出相符。它不能证明该权重在 RV1126B 产品输入上的检测质量。WIDER 320×320 同尺寸评估中 Easy/Medium/Hard 为 63.75/55.93/32.62%，与官方 320×320 模型的 77.83/62.17/27.61% 混合；120 帧跨尺寸业务试跑也出现大量误检。产品方案需单独训练或微调，之后在独立盲测集和目标芯片上验收。

---

## 4. 纯 W8A8 量化（MSE-256 → batch=8 TQT）

在 Windows（或独立 CPU 环境）的仓库根目录运行 PowerShell。需要 Python 3.10 + `torch==2.5.1+cpu` + [requirements-esp-ppq.txt](../requirements-esp-ppq.txt)（`esp-ppq==1.3.11`）：

```powershell
# 若尚未创建独立量化环境：
# py -3.10 -m venv .venv-s3-ppq
# $Q = '.venv-s3-ppq/Scripts/python.exe'
# & $Q -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
# & $Q -m pip install -r requirements-esp-ppq.txt

$Q = '..\..\espressif\espdl_poc\experiments\scrfd_tiny_ft320\.venv\Scripts\python.exe'
$Onnx = '..\..\espressif\espdl_poc\experiments\retinaface_s3_lite\source\s3_dp_lite_r1_128x96.onnx'
$Images = '..\..\espressif\espdl_poc\WIDER_val_for_scrfd\images'
$Out = '..\s3-lite-r1-quant-01'

& $Q scripts/quantize_s3_lite.py --onnx $Onnx --images $Images --out-dir $Out --mode tqt
if ($LASTEXITCODE) { throw 'S3-Lite 量化失败' }
```

- **新训练或重导的 ONNX：** 追加 `--retrained` 参数（允许输入 ONNX 哈希与归档不同，仍强制校验 256 张 RGB 校准张量、ONNX 结构与 70 算子纯 W8A8 审计）。
- **备选 R2（免 TQT）：** 传 R2 ONNX 并改用 `--mode mse`。
- **完整语义等价与 134 帧回归验收：** 在 `../espressif/espdl_poc/experiments/retinaface_s3_lite/` 运行 `quantize_reproduce.py` 或 `evaluate.py`，详见该目录 `REPRODUCE.md`。

---

## 5. 冻结成品与板端契约摘要

| 工件 | 字节 / 节点 | SHA-256 | CoreS3 64 KiB (stock 3.3.14) | 120 帧实板 AP50 / mAP50–95 | 14 帧实板 MFN128D |
|---|---:|---|---:|---:|---:|
| **主选 `retinaface_s3_lite_r1_tqt_w8a8.espdl`** | 138,768 / 53 | `619a8932fe4491a6c5ee92ae217927666e2d45886631e3973e533a881d86304f` | **21.662 ms**（134 帧中位 21.380 ms） | **77.76% / 39.89%**（`th=0.55`: 98/194, FP=2） | **14/14 一致** |
| 备选 `retinaface_s3_lite_r2_mse256_w8a8.espdl` | 139,424 / 54 | `79d352520caa1807060a236df8c45991fc4ff219f39e7c82f0dcf057c94a5f00` | **21.620 ms** | **80.09% / 41.59%**（`th=0.60`: 94/194, FP=1） | 14/14（主机五点） |

- **输入定点契约：** `input` NHWC INT8 `[1,96,128,3]`、`exponent=+1`（`scale=2.0`），RGB 原像素，与留机 SCRFD-tiny 预处理一致。
- **九路输出指数（R1 TQT）：** `cls_s8=-4, bbox_s8=-4, landm_s8=-3, cls_s16=-4, bbox_s16=-4, landm_s16=-3, cls_s32=-4, bbox_s32=-5, landm_s32=-4`。
