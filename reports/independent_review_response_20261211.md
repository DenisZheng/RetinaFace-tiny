# RetinaFace-tiny（MobileNetV2-0.35）独立评审逐项执行与核查报告

本文档面向独立评审 Agent，汇总按《独立评审结论与后续建议》逐项执行 Step 1 与 Step 2-A 后的完整实测数据、代码修改、验证证据与本地离线工件清单。**所有引用的权重、ONNX、训练日志、校准与业务数据均已同步至本机，支持离线核查。**

---

**2026-12-14 已选定 [B3-B TQT](w8a8_20261214.md)**。B3-B 和 B3-C 均通过主机及 CoreS3 历史回归，MFN128D 各 14/14 帧判定与基准一致。以下为 12 月 11 日的 PTQ 对照与 B4 快照，不作为当前训练计划。

## 一、核心核查结论

1. **归因结论已闭环**：代码起点、ONNX 导出与 CoreS3 板端前/后处理均非掉分主因。B2 纯 W8A8 未过 72.09% 门槛由两层叠加造成：
   - **第一层（分辨率尺度衰减吃光余量）**：同一 B2 权重在 120 帧业务 RGB565LE 帧上，PyTorch FP32 从 320×320 的 **92.41%（143/194）** 降到 128×96 的 **72.55%（95/194）**（−19.86 pp，小脸命中从 80/124 掉至 38/124）。128×96 FP32 虽已过 72.09% / 86 门槛，但余量仅 **+0.46 pp**。
   - **第二层（纯 W8A8 PTQ 掉分）**：原 KL-32 掉 −6.93 pp 至 65.62%；主机消融证实，改用无 Equalization 的 **MSE-256**（输入 `exponent=+1`，零高光截断）可将 B2 纯 W8A8 追回 **+3.58 pp 至 69.20%（93/194）**，但仍残留 −3.35 pp 量化损失，靠调 PTQ 参数无法让 72.55% 的 FP32 过线。
2. **评审指出的量化高风险点已逐一实测**：
   - 仅提高 KL 步数（32 → 256）无效（65.62% → 65.42%）；
   - 输入 `exponent=0` 确实削平了 120 帧中 **5.37%** 的通道值（237,334 / 4,423,680，涉及 115/120 帧），但单改输入 `exponent=+1` 仅涨 **+0.33 pp**（65.42% → 65.75%）；主要量化损失来自 KL 在中间层/输出头选偏及 Equalization 负收益；
   - 复刻 SCRFD-tiny 路线（320×320 256 图校准并覆写输入为 128×96 推理）的等价主机仿真最优为 **69.23%**（MinMax），不高于 128×96 直接校准的 **69.20%**（MSE）。
3. **正式量化脚本已按 Step 2-A 修复并通过单测**：`RetinaFace-tiny/scripts/quantize_espdl.py` 已将默认校准步数改为 256、开放 `--calib-algorithm`（默认 `mse`）、改用 4:3 等比无形变相机几何（含 RGB565LE 模拟）并在报告中记录输入层 `exponent`；40 项单测全部通过（本机无 CUDA 跳过 1 项 AMP 测试），256 张校准张量与归档逐字节一致。
4. **纯 W8A8 PTQ 天花板已摸清**：将无 Equalization 的 `mse_256` / `minmax_256` / `percentile_256` 扩展复测至更高 FP32 的 B3-A（74.71%）、B3-B（72.87%）、B3-C（75.96%），四个模型在全部 PTQ 配方下最高仍停在 **70.60%**（B3-B `minmax_eq_256`，差 1.49 pp）。下一步应走**纯 W8A8 QAT**（配合 Step 2-C 的 128×96 尺度分析）。

---

## 二、Step 1：同一权重 + 同一 120 帧五节点归因表

### 2.1 权重与训练溯源（核对自 `offline_54_retinaface_20261211/b2/`）

- **权重文件**：`offline_54_retinaface_20261211/b2/mobilenet_v2_0.35_best.pth`（epoch 250 EMA，1,421,370 B）
- **SHA-256**：`24f5ca556f2abcbf1eefe1a0cf9f52aa4db6855c76413a8ba137cb4eed7f4e49`
- **产出源码 commit**：`8a51cc3ff2185687846cf31c4123f3ff5dfd2749`（见 `run-manifest.txt`，无工作区未提交 B3/B4 改动混入）
- **完整训练命令**（见 `run_train_b2_250.sh`）：`python -u train.py --network mobilenet_v2_0.35 --train-data /data/train --val-data /data/val --save-dir /out/train-b2-250 --batch-size 32 --num-workers 8 --epochs 250 --learning-rate 1e-2 --min-learning-rate 1e-4 --warmup-epochs 5 --lr-schedule linear --weight-decay 5e-4`
- **初始化方式**：`pretrain=False` 从头训练，未传 `--resume`，SGD+Nesterov、EMA、AMP、梯度裁剪 10。
- **固定业务帧**：`../espressif/esp-who-cores3-custom/build/rect128x96/input/wider-rgb565le.bin`（120 帧 320×240 RGB565LE，194 个有效标注，manifest SHA-256 `58ee3da9...`，pack SHA-256 `19d9e2ed...`）。注：120 张源图与 WIDER val 重合，用作历史回归；256 张校准图按文件名、JPEG SHA-256、BGR 像素哈希均与 120 帧零重合。

### 2.2 五节点实测结果

| 节点 | 三类指标分开记录 | ≤2 FP 命中 / 0.50 阈值 | 核验事实与误差证据 |
| --- | --- | --- | --- |
| **1. PyTorch FP32（320×320）** | 官方 WIDER（3,226 图）：**Easy 82.83% / Medium 74.50% / Hard 45.41%**<br>120 帧业务 AP50：**92.41%** | **143/194**（thr 0.9116）<br>0.50：171 / 22 FP | 320×240 RGB565LE 居中均值补边至 320×320（不放大）。小脸 80/124、较大脸 63/70、边缘 34/44。 |
| **2. PyTorch FP32（128×96）** | 120 帧业务 AP50：**72.55%**（比 320 降 −19.86 pp） | **95/194**（thr 0.7483）<br>0.50：115 / 16 FP | 板端一致 RGB565LE → 2.5× 定点双线性 → BGR 减 `[104,117,123]`。小脸 38/124、较大脸 57/70、边缘 21/44。**分水岭 1 通过**，但仅余 +0.46 pp。 |
| **3. ONNX Runtime FP32（128×96）** | 120 帧业务 AP50：**72.55%** | **95/194**（thr 0.7483）<br>0.50：115 / 16 FP | 锁定 ONNX `2c5a6472...`。120 帧逐头对拍：最大原始误差 `1.872e-5`（`landm_s8` 80 个、`bbox_s8` 3 个、`landm_s16` 1 个超 `atol=1e-5`），解码框/五点最大误差 `2.14e-4 / 3.05e-4 px`，**NMS 0 帧差异**。无精度损失。 |
| **4. ESP-PPQ 纯 W8A8 主机（128×96）** | 原 KL-32：**65.62%**（−6.93 pp）<br>原 KL+Eq-32：**64.48%**<br>新 MSE-256：**69.20%**（−3.35 pp） | KL-32：**91/194**（0.50：93/5）<br>KL+Eq-32：**85/194**<br>MSE-256：**93/194**（0.50：100/4） | **分水岭 2 命中**：纯 W8A8 量化把 72.55% 打到 72.09% 门槛以下。9 路头 MAE 见 `.tmp_b2_attribution_20261211/step2a_quant_ab_results.json`。 |
| **5. CoreS3 实板（128×96）** | 原 KL-32：**65.62%**<br>原 KL+Eq-32：**64.48%** | KL-32：**91/194**（0.50：93/5）<br>KL+Eq-32：**85/194** | 归档 `RetinaFace-tiny/reports/b2_business_20261207/results.json`：主机与实板 TP/FP 曲线点（193/193、182/182）完全一致，输入 CRC 525/525。**分水岭 3 排除**，板端无额外掉分。 |

---

## 三、Step 2-A：量化高风险点逐项消融与脚本修复

### 3.1 同一 B2 权重 + 同一 256 张零重合校准集消融

| 配方 | 输入 `exp` | 120 帧 AP50 | ≤2 FP 命中 | 0.50 命中 / FP | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| `kl_32`（基线复现） | `0` | 65.62% | 91/194 | 93 / 5 | 与归档一致 |
| `kl_256` | `0` | 65.42% | 84/194 | 93 / 7 | 仅提步数至 256 无效，输入仍为 `exp=0` |
| `kl_eq_256` | `0` | 64.29% | 88/194 | 92 / 4 | Equalization 扣分 −1.13 pp |
| `kl_256`（仅强制输入 `exp=+1`） | `+1` | 65.75% | 91/194 | — | 消除 5.37% 高光截断仅涨 +0.33 pp |
| `percentile_256` | `+1` | 68.06% | **94/194** | 100 / 5 | 全图切换算法后显著回升 |
| `minmax_256` | `+1` | 69.05% | 80/194 | 101 / 5 | AP50 +3.43 pp，高分段多误检 |
| `minmax_eq_256` | `+1` | 67.89% | 88/194 | 96 / 3 | Equalization 扣分 −1.16 pp |
| **`mse_256`** | **`+1`** | **69.20%** | **93/194** | 100 / 4 | **128×96 最佳纯 W8A8（+3.58 pp），9 路头 MAE 最小** |
| `kl_320cal_run128`（320 校准迁移） | `0` | 60.71% | 79/194 | 73 / 1 | 复刻 SCRFD 320 校准 + 128×96 推理，KL 更差 |
| `mse_320cal_run128`（320 校准迁移） | `+1` | 68.72% | 90/194 | 103 / 6 | 略低于 128×96 `mse_256` |
| `minmax_320cal_run128`（320 校准迁移） | `+1` | 69.23% | 87/194 | 103 / 4 | 与 128×96 `mse_256` 持平，未过线 |

### 3.2 `RetinaFace-tiny/scripts/quantize_espdl.py` 修复与验证

- **修改内容**（`RetinaFace-tiny/scripts/quantize_espdl.py`、`RetinaFace-tiny/tests/test_experiment_b.py`）：
  1. `--calib-steps` 默认值由 `32` 改为 `256`；新增 `--calib-algorithm`（`mse`/`minmax`/`percentile`/`kl`，默认 `mse`）。
  2. `CalibDataset` 改为 `preprocess_camera_bgr`：4:3 等比居中补灰边至 320×240，默认模拟 RGB565LE + 2.5× 定点双线性缩至 128×96 并减 BGR 均值（可选 `--no-rgb565-sim` 关闭 RGB565LE 模拟）；支持递归读取子目录图片。
  3. 量化报告新增 `input`（含 `bits`/`scale`/`offset`/`exponent`）与 `output_exponents`。
- **验证命令与输出**：
  - 全量单测：`RetinaFace-tiny/.venv/Scripts/python.exe -B -X utf8 -m unittest discover -s tests -v` → `Ran 40 tests in 9.315s`，`OK (skipped=1)`（本机无 CUDA，跳过 1 项 CUDA AMP 测试）。
  - 256 张校准张量逐字节对齐：`QUANTIZE_ESPDL_CALIB_BIT_EXACT=PASS count=256 sha256=89b68f19f6a579ed3f3dc7bfc439c869aae0124f7d51584958f889be014a9a0c`。

### 3.3 扩展复测（B3-A / B3-B / B3-C 无 Equalization 纯 W8A8）

固定同一 256 张校准集与 120 帧业务包，全部输入 `in_exp=+1`（结果存 `.tmp_b2_attribution_20261211/b3_noeq_w8a8_results.json`）：

| 模型（128×96 FP32） | `mse_256` | `minmax_256` | `percentile_256` | 该模型历史最佳 PTQ |
| --- | ---: | ---: | ---: | ---: |
| B2（72.55% / 95） | **69.20% / 93** | 69.05% / 80 | 68.06% / 94 | 69.20% / 93（`mse_256`） |
| B3-A（74.71% / 103） | 67.39% / 95 | 68.21% / 92 | 66.21% / 89 | 68.49% / 91（`kl_eq_256`） |
| B3-B（72.87% / 105） | 70.15% / 89 | 69.11% / 91 | 69.91% / 86 | **70.60% / 91**（`minmax_eq_256`） |
| B3-C（75.96% / 99） | 66.89% / 82 | 68.10% / 87 | 67.13% / 82 | 69.88% / 86（`kl_32`） |

---

## 四、硬约束核对与未完成项

- **纯 W8A8**：本轮全部量化测试均为 `num_of_bits=8`、`int16_ops=[]`，未引入 INT16 混合精度。
- **三类指标分开**：官方 WIDER、训练内部 AP50、120 帧业务 FP32/W8A8 主机与实板均严格分列。
- **防数据泄露**：256 张校准图与 120 张业务图零重合（已哈希核验）。
- **后续处理**：TQT 达标后已完成两组实板回放，不触发 QAT 和小脸适配。B4（ATSS）在此处仅有第 37 轮快照，不计入本次选型。

---

## 五、本地离线核查资料清单（无需连接 54 号机）

所有后续测试与核查所需文件已从 `hagrid54` 同步至本机 `offline_54_retinaface_20261211/`（共 27 文件，32.22 MB，完整哈希表见 `offline_54_retinaface_20261211/manifest_sha256.json`）：

| 本地路径 | 内容与 SHA-256 |
| --- | --- |
| `offline_54_retinaface_20261211/b2/` | B2 `best.pth`（`24f5ca55...`）、`b2_ema_128x96.onnx`（`2c5a6472...`）、`b2_ema_320.onnx`（`1e4b5224...`）、`run-manifest.txt`、`run_train_b2_250.sh`、`TRAINING_SUMMARY.md`、`train-b2-250.log`、`wider_b2_results.json` |
| `offline_54_retinaface_20261211/b3a/` | B3-A `best.pth`（`8e8cc777...`）、`b3a_ema_128x96.onnx`（`255bd007...`）及训练/评估日志 |
| `offline_54_retinaface_20261211/b3b/` | B3-B `best.pth`（`402683fc...`）、`b3b_ema_128x96.onnx`（`1bd3bc4b...`）及训练/评估日志 |
| `offline_54_retinaface_20261211/b3c/` | B3-C `best.pth`（`7f88a821...`）、`b3c_ema_128x96.onnx`（`3537bdb9...`）及训练/评估日志 |
| `offline_54_retinaface_20261211/b4_snapshot/` | B4 运行至 epoch 37 时的 `best.pth` 快照（`3a135218...`）、`run-manifest.txt`、`train-b4-50.log`（非最终 50 轮权重） |
| `offline_54_retinaface_20261211/widerface_labels/` | WIDER FACE `train/label.txt`（17 MB）与 `val/label.txt`（698 KB），供离线分析 128×96 小脸像素分布 |
| `.tmp_b2_attribution_20261211/` | 本轮 Step 1 与 Step 2-A 的全部复现脚本与 JSON 结果（`step1_results.json`、`step2a_quant_ab_results.json`、`step2a_ablation_results.json`、`b3_noeq_w8a8_results.json`） |
| `RetinaFace-tiny/reports/b2_business_20261207/` | 历史 CoreS3 实板与主机对拍归档（`results.json`、`calibration.json`、`onnx_nine_outputs.json`、`checks.log`） |
