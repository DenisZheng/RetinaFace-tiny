# RetinaFace-tiny S3-Ref / S3-Lite 阶段一：结构与速度筛选报告

- **日期：** 2026-12-15
- **阶段定位：** 仅完成结构审计、九路输出契约核验、SRAM/PSRAM 落点分析与未修改 stock ESP-DL 3.3.14 四模型板端速度筛选。
- **重要边界：** S3-Ref / S3-Lite 本次使用**固定种子随机权重 + 32 图 MSE 简易 W8A8（无 TQT）**，只用于验证结构、图融合、SRAM 落点和板端速度，**不代表精度达标**；未启动任何长训，也未引入 DIoU / QFL / ATSS / TQT。

## 1. 结论

**S3-Lite（S4=48）在未修改 stock ESP-DL 3.3.14、单核 64 KiB 内部 SRAM 预算下实测中位数 21.576 ms（P95 21.577 ms），已低于 25 ms 硬门槛，且比同固件下的 SCRFD-tiny（22.880 ms）快 1.304 ms。建议批准 S3-Lite 进入阶段二（128×96 矩形短训），不需要继续砍 S4=32。**

- **只换成 SCRFD 式特征路径、保留 RetinaFace 九路头（S3-Ref, S4=64）还剩多少速度差：** 64 KiB 下 S3-Ref 为 **22.948 ms**，对比 SCRFD-tiny 的 **22.880 ms** 仅慢 **0.068 ms（+0.3%）**，0 KiB 下为 **45.323 ms vs 44.361 ms**（+0.962 ms）。这证明原 B3-B 的 71.113 ms（+48.2 ms 差距）几乎全部来自 MobileNetV2/FPN/SSH 结构本身，而非 RetinaFace 九路检测头。
- **S4 从 64 减到 48（S3-Lite）省多少毫秒：** 64 KiB 下省 **1.372 ms**（22.948 → 21.576 ms，其中 S4 阶段从 4.791 ms 降至 3.518 ms，净省 1.273 ms）；0 KiB 下省 **8.650 ms**（45.323 → 36.673 ms）。后续是否损失特定尺度人脸须在阶段二短训后实测判定。

## 2. Stock ESP-DL 3.3.14 四模型同固件板测表

- **测量环境：** CoreS3 / ESP32-S3，ESP-IDF 5.4.4，**stock ESP-DL 3.3.14**（`dl_base_conv_loop.cpp` SHA-256 `f77c68a8d8b2dcee26d539c2806b9beb0d2c1d8a6059932bf61c3f87915fe4ff`，与冻结的 3.3.14 组件逐字节一致，不含任何自定义 TIE728 内核补丁），CPU 240 MHz，Quad PSRAM 80 MHz，XIP 开启，单核 `Model::run()`。
- **同帧输入：** 固定 320×240 RGB565 帧（CRC32 `3527628605`）缩放到 128×96 NHWC INT8（36,864 B，输入 exponent=1）；SCRFD / S3-Ref / S3-Lite 为 RGB 原像素，B3-B 为 BGR 减 `(104,117,123)`。
- **采样：** 每模型每预算档先热身 5 次，再测 30 次常规 `Model::run()`（共 240 样本），每次均逐字节比对 9 路 ESP-PPQ 主机金样；再独立跑 3 次 `get_module_info()`（1,836 条模块记录）。
- **探针固件：** `core_s3_model_bench.bin`，2,124,608 B，SHA-256 `9968c551da3192fd3a769faaaead30ed905bfd3cefc0dc419af5b096811c2300`。
- **完整原始日志：** `../espressif/espdl_poc/experiments/retinaface_s3_speed_screen/board_probe/board_logs/20261215-165003/result.json`。

| 模型（stock ESP-DL 3.3.14） | `.espdl` 体积 | 规划节点 | 卷积 MAC | 0 KiB 中位数 / P95 (ms) | **64 KiB 中位数 / P95 (ms)** | 64 KiB 相对 SCRFD | 9 路主机/板端一致 CRC32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SCRFD-tiny（留机交付包）** | 143,824 B | 53 | 13.519M | 44.361 / 44.373 | **22.880 / 22.886** | 1.000× | `724825040`（30/30） |
| **RetinaFace B3-B（历史选定包）** | 449,232 B | 141 | 17.323M | 85.269 / 85.279 | **71.113 / 71.124** | 3.108× | `2223423695`（30/30） |
| **S3-Ref（S4=64，随机权重简易 W8A8）** | 143,072 B | 54 | 13.551M | 45.323 / 45.327 | **22.948 / 22.950** | 1.003× | `3155411315`（30/30） |
| **S3-Lite（S4=48，随机权重简易 W8A8）** | **139,456 B** | **54** | **11.561M** | **36.673 / 36.697** | **21.576 / 21.577** | **0.943×** | `2488717027`（30/30） |

> 另列部署优化参考（不混入上表 stock 对照）：历史隔离探针中对 B3-B 加入定制 TIE728 1×1 等价内核后，64 KiB 为 **62.824 ms**、96 KiB 为 **59.421 ms**（`board_logs/20261215-134442/result.json`）。
> CRC32 仅用于核对同一模型、同一输入在主机 ESP-PPQ 与板端运行结果逐字节一致，不跨模型比较。

## 3. 分层耗时与热点（64 KiB vs 0 KiB，`get_module_info()` 3 次均值，ms）

| 阶段 | SCRFD 0 KiB | S3-Ref 0 KiB | S3-Lite 0 KiB | SCRFD 64 KiB | S3-Ref 64 KiB | S3-Lite 64 KiB |
|---|---:|---:|---:|---:|---:|---:|
| S2 (`p1`, 48×64) | 15.279 | 15.315 | 15.288 | 7.940 | 7.962 | 7.934 |
| S4 (`p2`, 24×32) | 15.968 | 16.074 | 8.676 | 4.825 | 4.791 | **3.518** |
| S8 (`p3`, 12×16) | 5.285 | 5.312 | 3.985 | 2.828 | 2.818 | 2.696 |
| S16 (`p4`, 6×8) | 1.056 | 1.001 | 1.080 | 1.033 | 1.023 | 1.043 |
| S32 (`p5`, 3×4) | 1.099 | 1.159 | 1.104 | 1.077 | 1.120 | 1.188 |
| Neck (`Resize+Add+DPUnit+Requant`) | 3.174 | 2.919 | 2.966 | 1.955 | 1.809 | 1.854 |
| PreHead + Head（9 路输出） | 3.703 | 3.815 | 3.803 | 3.439 | 3.676 | 3.553 |
| Profile 合计 | 45.564 | 45.595 | 36.901 | 23.097 | 23.199 | **21.786** |

64 KiB 下 S3-Lite 单层前 4 热点：
1. `/backbone/p1/p1.0/conv/Conv`（Stem `3→16, 3×3 s2`）：`5.346 ms`
2. `/backbone/p1/p1.1/conv2/conv/Conv`（S2 DW `16, 3×3`）：`1.358 ms`
3. `/backbone/p1/p1.1/conv1/conv/Conv`（S2 PW `16→16`）：`1.231 ms`
4. `/backbone/p2/p2.2/conv1/conv/Conv`（S4 PW `48→48`）：`1.172 ms`（S3-Ref `64→64` 为 `1.822 ms`）

## 4. 内存规划与真实缓冲区落点（64 KiB 档）

### 4.1 整体内存统计（`get_memory_info()`）

| 模型 | `input` 在 SRAM | `variable` Internal | `variable` PSRAM | `total` Internal |
|---|---:|---:|---:|---:|
| SCRFD-tiny | 是 | 65,536 B (64 KiB) | 49,152 B (48 KiB) | 90,000 B |
| RetinaFace B3-B | 是 | 65,536 B (64 KiB) | 172,032 B (168 KiB) | 117,660 B |
| S3-Ref | 是 | 65,536 B (64 KiB) | 49,152 B (48 KiB) | 87,620 B |
| S3-Lite | 是 | 65,536 B (64 KiB) | 49,152 B (48 KiB) | 87,600 B |

### 4.2 关键张量实际地址与落点（验证 S2/S4 重叠溢出规律）

64 KiB 档下实测证实了你的判断：**48 KiB 只是单张张量大小，由于输入与输出生命周期重叠，贪心内存规划器无法把两张 48 KiB（或 36 KiB）并发张量同时放进 64 KiB 片内 SRAM，而是采取 SRAM/PSRAM 交替乒乓分配：**

| 关键张量 | S3-Ref 大小 / 落点 | S3-Lite 大小 / 落点 |
|---|---|---|
| `input` (`1×96×128×3`) | 36,864 B / **Internal SRAM** (`0x3fcbd070`) | 36,864 B / **Internal SRAM** (`0x3fcbd070`) |
| `p1.0` Stem 输出（S2） | 49,152 B / **PSRAM** (`0x3c200900`) | 49,152 B / **PSRAM** (`0x3c200900`) |
| `p1.1/conv1` S2 PW 输出 | 49,152 B / **Internal SRAM** (`0x3fcbd070`) | 49,152 B / **Internal SRAM** (`0x3fcbd070`) |
| `p1.1/conv2` S2 DW 输出 | 49,152 B / **PSRAM** (`0x3c200900`) | 49,152 B / **PSRAM** (`0x3c200900`) |
| `p2.0` MaxPool 输出（S4） | 12,288 B / **Internal SRAM** (`0x3fcbd070`) | 12,288 B / **Internal SRAM** (`0x3fcbd070`) |
| `p2.1/conv1` S4 PW1 输出 | 49,152 B / **Internal SRAM** (`0x3fcc0070`) | 36,864 B / **Internal SRAM** (`0x3fcc0070`) |
| `p2.1/conv2` S4 DW1 输出 | 49,152 B / **PSRAM** (`0x3c200900`) | 36,864 B / **PSRAM** (`0x3c200900`) |
| `p2.2/conv1` S4 PW2 输出 | 49,152 B / **Internal SRAM** (`0x3fcbd070`) | 36,864 B / **Internal SRAM** (`0x3fcbd070`) |
| `p2.2/conv2` S4 DW2 输出 | 49,152 B / **PSRAM** (`0x3c200900`) | 36,864 B / **PSRAM** (`0x3c200900`) |
| `p3.0` MaxPool 及全部 S8/Neck/PreHead/Head 输出 | 12,288 B 及以下 / **全部 Internal SRAM** | 9,216–12,288 B 及以下 / **全部 Internal SRAM** |

从 `p3`（S8）开始一直到 9 个最终输出头，S3-Ref 与 S3-Lite 的激活张量已全部驻留片内 SRAM；`var_psram` 仅需单个 48 KiB 缓冲槽（49,152 B），与 SCRFD 完全一致（B3-B 为 172,032 B）。

## 5. 九路输出契约、纯 W8A8 与单图 RGB 预处理核验

1. **结构与静态门：**
   - `RetinaFace-tiny/tests/test_s3_dp.py` 与既有回归全通过（共 49 项通过、1 项因本机无 CUDA 跳过）。
   - S3-Ref / S3-Lite 均为 44 层 Conv2d、54 个 EDL2 节点（44 Conv + 4 MaxPool + 2 Resize + 2 Add + 2 RequantizeLinear）、0 个非 16 对齐内部卷积、504 个 Anchor、9 路有序输出 `cls/bbox/landm × (s8, s16, s32)` 通道 `4/8/20`。
   - PyTorch vs ONNX 严格对拍（`atol=1e-5`）：Ref / Lite 原始输出最大绝对差均 `≤ 5.96e-8`。
   - ESP-PPQ 1.3.11 纯 W8A8 审计通过：全部 70 个 PPQ 算子位于 `ESPDL_S3_INT8`，对称 Power-of-2，8 位权重/激活 + 平台规定的 20 位 Conv bias，无 INT16 或混合精度。
2. **已知颜色 + 框 + 五点单图 RGB 契约核验：**
   - 构造 320×240 RGB 图：背景 `(10, 40, 220)`，人脸区 `[80, 60, 200, 180]` 像素 `(200, 120, 30)`，5 点坐标已知。
   - 等比 0.4× 缩放到 128×96（无补边）：中心像素严格保持 RGB `(200, 120, 30)`，映射框 `[32, 24, 80, 72]`，五点坐标精确同步缩放。
   - 按新 `.espdl` 实际输入 `exponent=1`（`scale=2.0`）量化：`[200, 120, 30] → int8 [100, 60, 15]`、`[10, 40, 220] → int8 [5, 20, 110]`；对比错误直接 `uint8→int8` 强转会得到 `[-56, 120, 30]`，确认不会误转。
3. **设备保护与留机恢复：**
   - `session.json` 记录 `stage=complete, restored=True`，五个保护区（分区表、NVS、PHY、官方图库、Custom 图库）前、中、后 SHA-256 完全一致；手势留机 APP（SHA-256 `4543044ab7fea8cd65807fd965f523f51c7661c9347d5dd7db3e35121b292ae4`）已恢复并自检通过。

## 6. 下一步建议

- **已满足速度筛选门（S3-Lite 21.576 ms ≤ 25 ms，139.5 KiB ≤ 200 KiB，54 节点 ≤ 70，11.561M MAC ≤ 13.5M）。**
- 建议进入阶段二：**补齐 128×96 矩形训练/验证与 RGB 数据管线，先用 `CE + HNM + fixed matcher + Smooth L1` 对 S3-Ref 和 S3-Lite 做同条件短训**，回答“S4 从 64 减到 48 损失哪些脸”；短训后再重定量化复测一次板端速度与内存落点，确认融合与 SRAM 分布未退化，再决定是否长训及是否进入 DIoU 替换对照。
