# RetinaFace-tiny S3-Lite（S4=48）训练、纯 W8A8 量化与 CoreS3 成品选型报告

- **日期：** 2026-12-16
- **选定主选模型：** **S3-Lite R1 TQT**（`s3_dp_lite`，S4=48，R0 250 轮 CE+HNM → R1 50 轮 QFL β=2 + HNM，128×96 RGB 原像素，纯 W8A8 MSE-256 + batch=8 TQT）
- **选定 `.espdl` 工件：** `../espressif/espdl_poc/experiments/retinaface_s3_lite/delivery/esp32s3/retinaface_s3_lite_r1_tqt_w8a8.espdl`（138,768 B，SHA-256 `619a8932fe4491a6c5ee92ae217927666e2d45886631e3973e533a881d86304f`）
- **备选对照模型：** **S3-Lite R2 MSE-256**（`../espressif/espdl_poc/experiments/retinaface_s3_lite/delivery/esp32s3/retinaface_s3_lite_r2_mse256_w8a8.espdl`，139,424 B，SHA-256 `79d352520caa1807060a236df8c45991fc4ff219f39e7c82f0dcf057c94a5f00`）
- **当前边界：** 本报告记录主机 120 帧历史回归评估、CoreS3 单核 64 KiB 成品速度/SRAM/CRC 复测以及 CoreS3 134 帧全链路实板回放与 MFN128D 识别验收结果（134/134 输入一致、1,206/1,206 输出一致、MFN128D 14/14 一致）；120 帧回归集与 WIDER val 存在重合，不替代独立盲测集验收；留机设备已恢复手势应用且未授权正式替换刷写。

## 1. 选型结论

**在满足纯 W8A8、≤200 KiB、≤70 节点、16 通道对齐和 CoreS3 64 KiB ≤25 ms 全部结构与速度硬门槛的前提下，选定 `S3-Lite R1 TQT` 作为新一版 128×96 人脸检测主选模型，保留 `S3-Lite R2 MSE-256` 作为高 mAP / 免 TQT 备选。**

选定 `R1 TQT` 的核心理由：

1. **速度与体积优于留机 SCRFD-tiny：** 在未修改的 stock ESP-DL 3.3.14、CoreS3 单核 64 KiB 下，`R1 TQT` 中位数 **21.662 ms**（P95 **21.671 ms**），快于同固件 SCRFD-tiny 的 **22.922 ms**（快 1.260 ms），远快于历史 B3-B 的 **71.100 ms**；体积 **138,768 B（135.5 KiB）**、**53 个 EDL2 节点**，总内部内存占用 **87,336 B**（比 SCRFD 的 90,000 B 更低）。
2. **低误检操作点召回最高：** 120 帧（194 有效脸）上，锁定阈值 `0.55` 命中 **98/194（小脸 42 / 非小脸 56，FP=2）**；更严误检锁定 `0.58` 命中 **95/194（小脸 40 / 非小脸 55，FP=1）**；AP50 **77.76%**、mAP50–95 **39.89%**，均显著超过现用 SCRFD（72.09% / 38.74% / 86 命中）与历史 B3-B（72.17% / 37.68% / 93 命中）。
3. **五点定位更贴合现有对齐链路：** 14 帧识别基准对比 SCRFD（320×240 像素空间），`R1 TQT` 14/14 全部检出，五点中位误差 **3.61 px**、P95 **6.77 px**（优于 `R2 MSE-256` 的 4.18 px / 7.04 px）。
4. **数值对拍需按样本报告：** 代表性输入中，R1 的 PyTorch/ONNX 最大绝对差为 `8.34e-6`。补充测试发现高对比度图 `0_Parade_Parade_0_364.jpg` 会超过 `1e-5`：128×96 有 1/2,016 个 bbox 值最大差 `1.41263e-5`；真实 R1 的 320×320 标准与 raw9 ONNX 上，该图 bbox/conf/landmarks 最大差为 `1.013279e-5 / 3.576e-7 / 1.508e-5`。因此不再把 `1e-5` 描述为所有图都通过；跨平台实测按 `atol=2e-5` 通过，ONNX 浮点差不改变本报告所列 ESP-DL INT8 产物与已完成的 CoreS3 CRC 回放验收。

未压线与待补齐项（如实记录）：
- 在 120 帧回归集 ≤2 FP 同阈值下，非小脸命中为 **56/70**（距离 `≥57/70` 门槛差 1 张；用户确认两版均不单独再冲这 1 张，按综合指标先选 R1）。
- 独立盲测集（非 WIDER val 重合）的产品最终签核尚未执行。

## 2. 架构与训练谱系

- **网络结构：** `RetinaFace(s3_dp_lite)`（`RetinaFace-tiny/models/backbones/s3_dp.py`），通道 `(3, 16, 48, 64, 64, 64)`，SCRFD 式 DPUnit 主干与逐级 nearest 2× Upsample + Add + DPUnit Neck + 每尺度检测前 DPUnit，保留 RetinaFace 原有 504 个 Anchor（S8 `12×16`、S16 `6×8`、S32 `3×4`，`min_sizes=[[8,16],[32,64],[128,256]]`、`variance=[0.1,0.2]`）与九路输出（`cls/bbox/landm` 每尺度 `4/8/20`）。
- **静态预算：** 卷积 MAC **11,560,704（11.561M）**、卷积权重及头部 bias **75,392**、含 BN 训练参数 **79,456**、非 16 对齐内部卷积 **0**、最大单张 INT8 输出激活 **49,152 B（48 KiB）**。
- **输入契约：** 128×96 RGB 原像素（0–255，不除 255、不减均值），与留机 SCRFD 一致；实际板端 INT8 输入字节按 `.espdl` 输入 `exponent=1`（`scale=2.0`）量化，经已知颜色/框/五点合成图端到端核对。
- **训练机器与数据：** `hagrid54`（`asc`，GTX 1060 6 GB，镜像 `retinaface-esp32-train:cu121` ID `894599481486`），WIDER train 402 批/轮（label SHA-256 `9845b2a68e42dc015de6045d752f5337419c82c890fc92500e9e6390081515e6`）、WIDER val（label SHA-256 `4d42a89243b0f03135dcfbded8a1f81022ab919377b1a88011d6bdce13077c00`），源码归档 SHA-256 `cbede481b5157b5fcf69642e21482531e0dd5d98ee8ec88defb35f65c37a4c5e`。

### 各阶段权重归档（完全隔离，互不覆盖）

| 阶段 | 配方（128×96 RGB, batch 32, workers 8, Smooth L1, fixed IoU 0.35） | WIDER val 128×96 最佳 AP50 | Best PTH 路径（相对 `../espressif/espdl_poc/experiments/retinaface_s3_lite/`） | Best PTH SHA-256 |
|---|---|---:|---|---|
| 30 轮短训 | CE + HNM，LR `0.01→0.0001`，warmup 3 | 10.8357% | （阶段二筛选已归档结论，未入最终交付） | `d9944711c26e18d0c020e06fe57158e0a7810bb3b4224a9629ede4b05f18bb35` |
| **R0（250 轮）** | CE + HNM，LR `0.01→0.0001`，warmup 5（epoch 247） | 12.4003% | `source/s3_dp_lite_r0_e250_best.pth` | `f421ebb9e5a20075ed07880e81f756db34afa1c8a8a0b67c25c221314e2bd9a8` |
| **R1（50 轮，主选父权重）** | 从 R0 best 热启动，QFL β=2 + HNM，LR `0.0005→0.00001` | 12.8736% | `source/s3_dp_lite_r1_best.pth` | `1948563dcb02c0f976cd09171284e9ad3d15c5acad32f943e623960fcce4f504` |
| **R2（50 轮，备选父权重）** | 从 R1 best 热启动，QFL β=2 + no-HNM，LR `0.0005→0.00001` | 12.9838% | `source/s3_dp_lite_r2_best.pth` | `11c0216c065edcef019a5cf8ced4ad61fd208e557a8e790752948013e012adea` |

## 3. 主机 120 帧回归与量化对照（全纯 W8A8）

校准使用 `RetinaFace-tiny/reports/b2_business_20261207/calibration.json` 指定的 256 张独立 WIDER 图，按新分支 **RGB 128×96 原像素**重新生成校准张量包（不复用 B3-B 的 BGR 张量）。ESP-PPQ 1.3.11 审计全部通过：70 个 PPQ 算子全部位于 `ESPDL_S3_INT8`，对称 Power-of-2，8 位权重/激活 + 平台规定 20 位 Conv bias，无 INT16 或混合精度。

| 模型 / 量化方式 | `.espdl` / 节点 | ONNX 最大绝对差 | **AP50** | **mAP50–95** | 锁定阈值命中（小脸 / 非小脸，FP） | ≤2 FP 诊断最大命中 | 14 帧五点对比 SCRFD |
|---|---:|---:|---:|---:|---|---|---|
| 现用 SCRFD-tiny（KL） | 143,824 B / 53 | `4.77e-6` | 72.09% | 38.74% | `0.50`: 86/194（FP=2） | 86/194 | 基线 |
| 历史 B3-B（MSE-256 + TQT） | 449,232 B / 141 | ≤`1e-5` | 72.17% | 37.68% | `0.50`: 92/194（FP=1） | 93/194 | 14/14 |
| S3-Lite 30 轮（MSE-256 无 TQT） | 138,768 B / 53 | `9.30e-6` | 74.71% | 37.34% | `0.50`: 125（64/61, FP=22） | 97（42/55, th=0.777, FP=2） | — |
| S3-Lite R0 250 轮（MSE-256 无 TQT） | 138,784 B / 53 | `1.57e-5` | 74.91% | 38.72% | `0.50`: 125（66/59, FP=26） | 81（30/51, th=0.887, FP=2） | 14/14（3.61 / 7.57 px） |
| S3-Lite R1（FP32） | — | `8.34e-6` | 79.75% | 40.26% | `0.50`: 106（48/58, FP=4） | 99（43/56, th=0.568, FP=2） | — |
| S3-Lite R1（MSE-256 无 TQT） | 138,768 B / 53 | `8.34e-6` | 77.00% | 39.27% | `0.50`: 107（52/55, FP=10） | 87（34/53, th=0.637, FP=2） | 14/14（4.12 / 7.04 px） |
| **S3-Lite R1 TQT（主选）** | **138,768 B / 53** | **`8.34e-6`** | **77.76%** | **39.89%** | **`0.55`: 98（42/56, FP=2）**<br>`0.58`: 95（40/55, FP=1） | **98（42/56, th=0.562, FP=2）** | **14/14（3.61 / 6.77 px）** |
| S3-Lite R2（FP32） | — | `1.12e-5` | 78.81% | 41.21% | `0.50`: 109（52/57, FP=8） | 96（41/55, th=0.581, FP=2） | — |
| **S3-Lite R2 MSE-256（备选）** | **139,424 B / 54** | `1.12e-5` | **80.09%** | **41.59%** | **`0.60`: 94（38/56, FP=1）** | 96（40/56, th=0.593, FP=1） | 14/14（4.18 / 7.04 px） |
| S3-Lite R2 TQT（弃选） | 139,424 B / 54 | `1.12e-5` | 77.42% | 40.61% | `0.60`: 91（37/54, FP=3） | 87（33/54, th=0.637, FP=1） | 14/14（4.12 / 7.45 px） |

## 4. CoreS3 Stock ESP-DL 3.3.14 成品速度、SRAM 落点与一致性复测

- **条件：** 同一 CoreS3、ESP-IDF 5.4.4、**未修改 stock ESP-DL 3.3.14**（`dl_base_conv_loop.cpp` SHA-256 `f77c68a8d8b2dcee26d539c2806b9beb0d2c1d8a6059932bf61c3f87915fe4ff`）、240 MHz CPU、80 MHz Quad PSRAM、单核 `Model::run()`、同一历史第 15 帧（CRC32 `3527628605`，128×96 NHWC INT8），每模型每档 5 次热身 + 30 次常规采样（共 240 样本、1,830 条模块记录），全部逐字节匹配主机 ESP-PPQ 9 路金样。
- **探针与日志：** 探针 APP SHA-256 `0df1bb79f237363c9a469d8d433f8490e566d15e89bbc0163eb8b4d0b523f156`；归档原始日志 `../espressif/espdl_poc/experiments/retinaface_s3_lite/reports/board_speed_screen_20261216.json`。

| 模型（stock ESP-DL 3.3.14） | `.espdl` / 节点 | 0 KiB 中位 / P95 (ms) | **64 KiB 中位 / P95 (ms)** | 64 KiB 相对 SCRFD | `var_int` / `var_psram` / `tot_int` | 9 路主机/板端一致 CRC32 |
|---|---:|---:|---:|---:|---:|---:|
| SCRFD-tiny（留机） | 143,824 B / 53 | 44.030 / 44.041 | **22.922 / 22.927** | 1.000× | 64 KiB / 48 KiB / 90,000 B | `724825040`（30/30） |
| RetinaFace B3-B（历史） | 449,232 B / 141 | 85.036 / 85.049 | **71.100 / 71.108** | 3.102× | 64 KiB / 168 KiB / 117,660 B | `2223423695`（30/30） |
| **S3-Lite R1 TQT（主选）** | **138,768 B / 53** | **36.376 / 36.419** | **21.662 / 21.671** | **0.945×（快 1.26 ms）** | **64 KiB / 48 KiB / 87,336 B** | `445966467`（30/30） |
| S3-Lite R2 MSE-256（备选） | 139,424 B / 54 | 37.357 / 37.397 | **21.620 / 21.629** | **0.943×（快 1.30 ms）** | 64 KiB / 48 KiB / 87,600 B | `1367030788`（30/30） |

- **64 KiB 分层耗时（`get_module_info()` 3 次均值，ms）：**
  - `S3LiteR1TQT`：`S2=7.933 | S4=3.626 | S8=2.725 | S16=0.977 | S32=1.146 | Neck=1.911 | PreHead=1.543 | Head=2.043`（合计 21.904 ms）。
- **64 KiB 内存落点：** `input`（36 KiB）驻留内部 SRAM；S2/S4 四个 `relu` 输出按乒乓策略落 PSRAM（48 KiB 缓冲槽），从 `p3`（S8）到 Neck、PreHead 及 9 路最终输出**全部驻留片内 SRAM**，与阶段一随机权重结构筛选结果一致。
- **输入输出定点契约（`S3-Lite R1 TQT`）：** 输入 `input` NHWC INT8 `exponent=1`；九路输出 `cls_s8, bbox_s8, landm_s8, cls_s16, bbox_s16, landm_s16, cls_s32, bbox_s32, landm_s32` 对应 `exponent=[-4, -4, -3, -4, -4, -3, -4, -5, -4]`。
- **设备恢复：** 临时板测结束后已恢复留机手势 APP（SHA-256 `4543044ab7fea8cd65807fd965f523f51c7661c9347d5dd7db3e35121b292ae4`），启动自检通过，`stage=complete, restored=True`，五个保护区前、中、后 SHA-256 完全一致。

## 5. CoreS3 134 帧全链路实板回放与 MFN128D 识别验收（对比 SCRFD-tiny）

- **会话与镜像：** Session `20261216-112941`，隔离回放固件 `probe.bin`（3,418,848 B，SHA-256 `c96dedd76728d9a6227f1a1210a664cda99676385971dd3d2ed11e057bceaf1b`），只读挂载机内既有 NVS 人脸库（`count=1, next=2, MFN128D`），板端实跑 `S3-Lite R1 TQT` 134 帧（前 14 帧五点对齐后直跑板端 MFN128D 识别 + 后 120 帧检测评估）。
- **逐字节一致性：** 输入 CRC **134/134** 一致，九路输出 CRC **1,206/1,206** 与主机 ESP-PPQ 逐字节 100% 一致；134 帧实板单核推理耗时中位 **21.380 ms**、P95 **21.557 ms**。
- **MFN128D 实板识别：** **14/14** 与历史基线 `id` 100% 一致（相似度范围 `-0.0278 ~ 0.7226`、中位 `0.3457`，五点相对 SCRFD 中位差 **3.61 px**、P95 **6.77 px**）。
- **留机恢复：** 回放结束后已自动恢复留机手势 APP（`4543044ab7fe...`），实景预览启动自检通过，五块保护区前后哈希完全一致（`restore_verified=true`）。

### 与现用 `SCRFD-tiny + MFN128D` 及历史 `B3-B TQT + MFN128D` 实板并排对比

| 对比项（CoreS3 实板，128×96） | 现用 SCRFD-tiny + MFN128D | 历史 B3-B TQT + MFN128D | **新主选 S3-Lite R1 TQT + MFN128D** | 新主选相对 SCRFD 变化 |
|---|---:|---:|---:|---|
| `.espdl` 体积 / 节点 | 143,824 B / 53 | 449,232 B / 141 | **138,768 B / 53** | **省 5.0 KiB**，节点数相同 |
| 64 KiB 单核耗时（stock ESP-DL 3.3.14） | 22.922 ms | 71.100 ms | **21.662 ms**（134 帧回放中位 **21.380 ms**） | **快 1.26 ms（-5.5%）** |
| 64 KiB 片内总内存 (`tot_int`) | 90,000 B | 117,660 B | **87,336 B** | **省 2.6 KiB 片内 SRAM** |
| 输入预处理契约 | 128×96 RGB 原像素 (`exp=1`) | 128×96 BGR 减均值 | **128×96 RGB 原像素 (`exp=1`)** | **预处理完全兼容** |
| 134 帧实板输入 / 输出逐字节一致 | 134/134 | 134/134 · 1,206/1,206 | **134/134 · 1,206/1,206** | 100% 一致 |
| **120 帧实板 AP50** | 72.09% | 72.17% | **77.76%** | **+5.67 pp** |
| **120 帧实板 mAP50–95** | 38.74% | 37.68% | **39.89%** | **+1.15 pp** |
| **120 帧实板低误检命中（FP ≤ 2）** | 86/194（`th=0.50`, FP=2） | 92/194（`th=0.50`, FP=1） | **`th=0.55`: 98/194（FP=2）**<br>`th=0.58`: 95/194（FP=1） | **同 FP 多抓 12 张脸（+14.0%）** |
| **14 帧实板 MFN128D 识别一致** | **14/14**（基线） | **14/14** | **14/14**（五点中位差 3.61 px） | **识别率完全持平，零退化** |

## 6. 相关文件与下一步

- 端到端复现手册：`RetinaFace-tiny/docs/s3_lite_reproduction.md`
- 方案文档：`RetinaFace-tiny/docs/s3_retinaface_architecture_retraining_plan.md`
- 阶段一速度筛选报告：`RetinaFace-tiny/reports/s3_speed_screen_20261215.md`
- 阶段二短训报告：`RetinaFace-tiny/reports/s3_short_train_20261215.md`
- POC 冻结交付与复现目录：`../espressif/espdl_poc/experiments/retinaface_s3_lite/`（含 `README.md`、`REPRODUCE.md`、`quantize_reproduce.py`、`evaluate.py`）
- 完整机器可读评估与板测数据：
  - `../espressif/espdl_poc/experiments/retinaface_s3_lite/reports/r1r2_mse256_eval_summary.json`
  - `../espressif/espdl_poc/experiments/retinaface_s3_lite/reports/r1r2_tqt_eval_summary.json`
  - `../espressif/espdl_poc/experiments/retinaface_s3_lite/reports/board_speed_screen_20261216.json`
  - `../espressif/espdl_poc/experiments/retinaface_s3_lite/reports/board_replay_134_20261216.json`
- 后续建议：在独立于 WIDER val 的盲测集上做最终产品签核；正式固件切换需单独授权。

## 7. 官方 RetinaFace 同尺寸 WIDER 对比与 RV1126B ONNX 验证

### 7.1 官方 MobileNetV1-0.25 比较

评测对象为工作区 `retinaface/retinaface_mobilenet0.25_Final.pth`，SHA-256 `5f7176d1ff4d2f0ae619b2dbad93aa5a832555281d7af1fe792beefd9417c487`。该权重严格加载到 biubug6 官方 MobileNetV1-0.25 参考实现；发布的 640×640 ONNX 与 PTH 对拍，loc/conf/landmarks 最大绝对差为 `1.7628e-5 / 1.1921e-7 / 2.9527e-5`（容差 `1e-4`）。报告和复现脚本在 [widerface_official_same_size_20261216.json](widerface_official_same_size_20261216.json) 与 [`scripts/compare_widerface_sizes.py`](../scripts/compare_widerface_sizes.py)。

| 尺寸（宽×高） | 模型 | WIDER Easy / Medium / Hard AP | 参数量 | 卷积 MAC |
|---|---|---:|---:|---:|
| 128×96 | 官方 MobileNetV1-0.25 | 27.35 / 14.84 / 6.18% | 426,608 | 29.434M |
| 128×96 | S3-Lite R1 | **55.90 / 38.96 / 16.41%** | **79,456** | **11.561M** |
| 320×320 | 官方 MobileNetV1-0.25 | **77.83 / 62.17 / 27.61%** | 426,608 | 245.286M |
| 320×320 | S3-Lite R1（128×96 训练权重） | 63.75 / 55.93 / **32.62%** | **79,456** | **96.339M** |

两模型均用同一 WIDER Val 3,226 张图片、同一评估器、score threshold `0.02`、NMS IoU `0.4`、pre-NMS top-k `5000`、post-NMS top-k `750`。各自使用合法预处理：官方为 BGR 减 `[104,117,123]`，S3-Lite 为 RGB 0–255 原像素。WIDER Val 用于 R1 训练轮次选择，因此这组结果是标准验证集比较，不是独立盲测。320×320 行用于说明跨尺寸能运行及其表现，不作为 320×320 产品部署验收。

### 7.2 RV1126B 320×320 ONNX 导出

以真实 R1 权重 SHA-256 `1948563dcb02c0f976cd09171284e9ad3d15c5acad32f943e623960fcce4f504` 分别导出 `standard` 三输出 ONNX 和 `raw9` 九头 ONNX；两者均通过 ONNX Runtime 推理，并与 PyTorch 对拍，随机输入和指定高对比度 WIDER 图片的 NMS Anchor 选择一致。导出命令见 [复现手册第 3.1 节](../docs/s3_lite_reproduction.md#31-rv1126b-通用-onnx真实-r1-权重导出-320320)。临时导出文件及 SHA-256 在 JSON 报告的 `r1_onnx_320_export` 字段中记录。

128×96 训练权重直接用于 320×320 会改变检测效果；WIDER AP 为 Easy/Medium 低于官方 320 模型，而 Hard 高于官方，且历史 120 帧跨尺寸试跑误检显著增加。RV1126B 产品模型仍需单独训练或微调、独立盲测，并在目标芯片/RKNN 工具链完成验收。真实单图超 `1e-5` 的浮点舍入差异见本报告第 1 节和复现手册；标准 ONNX / raw9 推理可用 `atol=2e-5` 复验。

### 7.3 上游提交兼容性结论

已检查上游 `59c470588ea197a56cbd8e17e25fa42dd6b4d126`：SSH 5×5 中间特征重复计算与 WIDER 预测框写为整数两项功能修复都已存在于当前本地实现，浮点写框保留 4 位小数；剩余提交内容主要为格式/import 排序和 Ruff 配置。因此不合入该提交，避免无功能收益的冲突。
