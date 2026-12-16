# RetinaFace-tiny S3 特征路径重训练方案

## 文档状态

- **性质：** 下一轮结构改造、训练、量化和 CoreS3 验收方案。
- **当前状态：** 已获批先执行「结构和速度筛选」（仅验证 Ref=64 / Lite=48 的结构契约、SRAM 落点和 stock ESP-DL 四模型板端时延）；本方案不代表 S3-Lite 已达标，第一轮不排长训，不同时引入 DIoU、QFL、ATSS 或 TQT。
- **目标仓库：** `RetinaFace-tiny/`
- **目标输入：** `128×96`，部署张量为 `[1, 96, 128, 3]` NHWC INT8。
- **硬约束：** 纯 W8A8，不使用 INT16 或混合精度绕过门槛；用户业务帧不进入训练、校准、TQT 或超参数选择。

本方案把 SCRFD 作为速度和部署基线，保留 RetinaFace 的检测接口、Anchor、BBox 解码和五点输出。它替代继续在 B3-B 的 MobileNetV2/FPN/SSH 结构上做局部算子优化。

## 1. 结论与候选选择

### 1.1 主结论

B3-B 的主要问题是结构与 ESP32-S3 TIE728 执行路径不匹配，不是单纯参数量偏大：

- 高分辨率区域存在 `8→48` 的 6 倍扩展，单张输出激活为 `48×64×48 = 147,456 B = 144 KiB`，远超 64 KiB 片内 SRAM 预算。
- B3-B 有大量 `8 / 24 / 56` 等非 16 对齐通道。板端 Profile 中，42 个非对齐卷积层只占 45.5% MAC，却消耗 62.6% 的卷积时间。
- SSH 的多分支窄通道普通 3×3 卷积、Concat 和中间张量搬运进一步放大了开销。
- 深层 `56→336→56` 扩展占用大量权重，但 `128×96` 输入下 S32 特征图只有 `3×4`。

因此，新候选应同时满足：

1. S2 高分辨率阶段最多 16 通道，单张输出激活为 `48×64×16 = 49,152 B = 48 KiB`（不超过 48 KiB 上限）。48 KiB 仅是一张张量的大小，DPUnit 在 S2 的输入、输出和工作区仍可能重叠，实际是否驻留片内 SRAM 必须由板端地址与内存规划核实。
2. 除输入 Stem 和最终检测输出头外，所有卷积输入、输出通道都是 16 的倍数。通道对齐只说明具备走 TIE728 16 通道快路径的前提，不能直接写成已走快路径，须以实测分层耗时和 `cyc/MAC` 验证。
3. 使用 SCRFD 式 `Pointwise + Depthwise 3×3 + ReLU`，移除 FPN/SSH 多分支路径。
4. 把总 MAC 控制在 13.5M 以下，优先目标为 10M 至 12M。
5. 保留 RetinaFace 的 504 个 Anchor、两分类九路输出和五点定位接口。

### 1.2 候选优先级

| 候选 | 用途 | 决策 |
|---|---|---|
| **S3-Lite，S4=48** | 主候选 | 首轮优先实现、导出并跑 stock ESP-DL 板端测速；若达到 ≤25 ms 再进矩形短训 |
| S3-Ref，S4=64 | 结构对照 | 原样保留，不因 13.551M 略超 13.5M 而改动 S32；用于回答“只换成 SCRFD 式特征路径后还剩多少速度差” |
| S4=32 | 后续压缩候选 | 只有 S3-Lite 明显超过 25 ms 且分层耗时确认慢在 S4 时再测试；若主要慢在 S2 或 Neck，不盲砍 S4 |

S3-Ref 的静态 MAC 为 13.551M，比 13.5M 硬门槛多 0.051M，原样留作诊断对照，不作为严格满足结构门槛的正式候选。S3-Lite 静态 MAC 为 11.561M，比 S3-Ref 少约 1.99M MAC，是正式主线。

## 2. 已锁定的 SCRFD 与 B3-B 基线

### 2.1 SCRFD 交付来源

已核对 `SCRFD-tiny` 仓库和 ESP-DL 交付材料：

| 项目 | 记录 |
|---|---|
| CoreS3 交付 `.espdl` | `espdl_poc/experiments/scrfd_tiny_ft320/delivery/esp32s3/scrfd_tiny_ft320_w8a8.espdl` |
| 交付模型 SHA-256 | `e60ec5efc2491e7af94899c79f1abd515c1ae3f209511886932fe93fa129dbfd` |
| 源 checkpoint SHA-256 | `11a1e9aaf12e4aa03ae296ff932e9fdaa639999f7af46020d60d59da8f346903` |
| 交付源码来源 commit | `307ebc5e15f4d5702834bec7f333ea3f2a1d3816` |
| 图绑定 native SHA-256 | `bdaa15ee5f8e6fbbfa04759eb196c89febcc88f2902e8c42ea71f04d1cbb2f92` |
| 重建文件 SHA-256 | `07cbfaffabb5b54ba1ed7d0a798a4a1b441219eed85e553859eed9e3d42c86ec` |
| 图语义核对 | `semantic_equal=true` |
| ESP-DL 平台 | `ESPDL_S3_INT8` |

当前 `SCRFD-tiny` 工作树 HEAD 为 `0e3fd05808716d460de766ae3a5673a734a92b23`。已核对 `nets/nn.py`、`utils/util.py`、`utils/args.yaml` 等关键文件与交付来源 commit 的差异，当前关键拓扑和训练配置没有变化。正式复现和报告仍以交付 provenance、模型 SHA、graph binding 以及板端日志为准，不能只凭分支名绑定模型。

SCRFD 相关复现入口：

- `espdl_poc/experiments/scrfd_tiny_ft320/REPRODUCE.md`
- `espdl_poc/experiments/scrfd_tiny_ft320/validation/esp32s3/graph_binding.json`
- `espdl_poc/experiments/retinaface_b3b_tqt/board_bench/RESULT.md`

### 2.2 CoreS3 速度基线

同一块 CoreS3、ESP-IDF 5.4.4、ESP-DL 3.3.14、240 MHz、单核和 64 KiB 内部预算下，已记录：

| 模型 | 64 KiB `Model::run()` 中位数 |
|---|---:|
| SCRFD-tiny | **22.611 ms** |
| B3-B 原始 ESP-DL 路径 | **71.161 ms** |
| B3-B 逐字节等价 TIE728 优化路径 | **62.824 ms** |

B3-B 的 96 KiB 优化后中位数为 59.421 ms。64 KiB 增加到 96 KiB 只节省约 3.4 ms，说明继续增加片内缓冲不能解决结构性差距。

新候选首轮必须使用同一套未修改的 ESP-DL 运行库测量。B3-B TIE728 优化结果单独作为旧结构的优化参考，不能混入“只改变网络结构”的第一轮对照。

## 3. S3 特征路径设计

### 3.1 统一空间尺寸

代码中的空间尺寸按 `H×W` 表示：

| 层级 | 特征图尺寸 | 说明 |
|---|---:|---|
| 输入 | `96×128` | RGB 或 BGR，需在训练前锁定 |
| S2 | `48×64` | Stem 后 |
| S4 | `24×32` | 第一次 MaxPool 后 |
| S8 | `12×16` | RetinaFace 第一检测尺度 |
| S16 | `6×8` | RetinaFace 第二检测尺度 |
| S32 | `3×4` | RetinaFace 第三检测尺度 |

### 3.2 DPUnit

沿用 SCRFD 的轻量模块形态：

```text
1×1 Pointwise Conv + BN + Identity
    → 3×3 Depthwise Conv + BN + ReLU
```

第一层 Pointwise 不加激活，Depthwise 后使用 ReLU。所有内部通道保持 16 的倍数，以具备走 TIE728 16 通道快路径的条件（实际是否走快路径以板端分层耗时核验）。

### 3.3 S3-Ref

S3-Ref 复刻 SCRFD 的特征路径，但将最终检测头替换为 RetinaFace 接口：

```text
输入 3
  → 3×3 Conv, stride=2, 3→16                 [S2, 48×64]
  → DPUnit 16→16                              [S2]
  → MaxPool 2×2
  → DPUnit 16→64                              [S4, 24×32]
  → DPUnit 64→64                              [S4]
  → MaxPool 2×2
  → DPUnit 64→64 ×3                           [S8, 12×16]
  → MaxPool 2×2
  → DPUnit 64→64 ×2                           [S16, 6×8]
  → MaxPool 2×2
  → DPUnit 64→64 ×3                           [S32, 3×4]
```

Neck：

```text
S32 → DPUnit 64→64
S32 上采样 + S16 → DPUnit 64→64
S16 上采样 + S8  → DPUnit 64→64
```

每个 RetinaFace 检测尺度再接一个检测前 `DPUnit 64→64`，然后连接分类、框和五点输出头。现有 FPN 和 SSH 不再参与该路径，不能把两套 Neck 叠加。

### 3.4 S3-Lite

S3-Lite 只改变 S4 的宽度，其他路径与 S3-Ref 相同：

```text
S2: 16
S4: 48
S8: 64
S16: 64
S32: 64
```

对应主干变化：

```text
S4: DPUnit 16→48 → DPUnit 48→48
S8: DPUnit 48→64 → DPUnit 64→64 ×2
```

48 是 16 的倍数，同样具备 16 通道对齐条件。S3-Lite 比 S3-Ref 少约 1.99M MAC，但保留 S8/S16/S32 的 64 通道，优先平衡小脸、中大脸和速度。

### 3.5 不直接复制 SCRFD 输出头

SCRFD 的训练和部署输出是单类 sigmoid、距离框解码；RetinaFace 新结构必须保留：

- 每个位置两个 Anchor，共 504 个 Anchor；
- 分类输出 4 通道，即 2 个 Anchor × 2 类 logits；
- BBox 输出 8 通道，即 2 个 Anchor × 4 个回归值；
- Landmark 输出 20 通道，即 2 个 Anchor × 10 个五点值；
- 三个尺度的九路输出顺序：

```text
cls_s8, bbox_s8, landm_s8,
cls_s16, bbox_s16, landm_s16,
cls_s32, bbox_s32, landm_s32
```

继续使用 RetinaFace 的 `PriorBox`、`variance=[0.1, 0.2]`、BBox 解码、五点解码和 NMS。不能直接复用 SCRFD 的分类指数、BBox 距离解码或输出绑定表。

## 4. 结构预算核算

以下是根据 S3 拓扑和 RetinaFace `4/8/20` 输出头计算的静态结果。候选尚未导出，表中参数是结构估算，不是已生成工件的 SHA 或板端测量。

| 结构 | 卷积 MAC | 卷积权重及头部 bias | 含 BN 的训练参数 | 最大单张 INT8 输出 |
|---|---:|---:|---:|---:|
| SCRFD 实际代码 | 13,519,104 | 78,362 | 82,554 | 49,152 B |
| S3-Ref | 13,551,360 | 78,752 | 82,944 | 49,152 B |
| S3-Lite | 11,560,704 | 75,392 | 79,456 | 49,152 B |
| S4=32 后续候选 | 9,963,264 | 72,544 | 76,480 | 49,152 B |

S2 最大输出为：

```text
48 × 64 × 16 × 1 byte = 49,152 bytes = 48 KiB
```

S3-Ref 的静态 MAC 比 13.5M 门槛高约 0.051M，因此只作为结构对照。S3-Lite 通过 MAC 目标，且保留 48 KiB 激活上限。

参数量不能直接等同于 `.espdl` 文件大小。训练图包含 BN 参数，导出时会折叠 BN，ESP-DL 文件还包含图节点、量化配置、指数、偏置和其他元数据。新结构必须重新导出并实际核对：

- `.espdl` ≤ 200 KiB；
- 总 MAC ≤ 13.5M；
- 任何单张 INT8 输出激活 ≤ 48 KiB；
- 非 16 对齐内部卷积为 0；
- 规划节点 ≤ 70；
- 实际 planner 内存分配通过 64 KiB 档测试。

48 KiB 仅是单张张量的大小约束，不能单独证明 64 KiB 预算下所有 S2 张量都能放进片内 SRAM。DPUnit 在 S2 的输入、输出和临时工作区仍可能重叠，各缓冲区的实际落点（内部 SRAM 或 PSRAM）和分层耗时必须在板端逐张量核实。

## 5. 输入、矩形训练和 Anchor

### 5.1 推荐输入契约与归因边界

新模型从随机初始化开始，新分支默认采用与留机 SCRFD 一致的 RGB 预处理契约：

```text
RGB，0–255 原像素，不除以 255，不减均值
```

这里的“原像素”是预处理定义；实际送入模型的 INT8 字节仍必须按**新导出 `.espdl` 自己的输入 `exponent`** 量化生成（即 `clip(floor(pixel / 2^exp + 0.5), -128, 127)`），不能把 `uint8` 像素直接强转成 `int8`，也不能复用 B3-B 的 BGR 校准张量。

对齐验证要求：在进入正式训练与量化前，必须用一张**已知颜色、带人脸框和五点标注的测试图**，端到端核清颜色通道顺序（R/G/B）、缩放与居中补边几何、框与五点坐标变换以及实际板端输入字节，确保与主机预处理完全一致。

归因边界：S3-Ref 与 S3-Lite 共享相同 RGB 输入和 128×96 训练尺度，二者之间的精度差异可直接归因于 S4 宽度；但 S3-Ref/Lite 与历史 B3-B（BGR 减均值、320×320 训练）的精度差异不能全部归因给网络结构，因为输入契约和训练尺度也同步发生了变化。

如果后续选择 BGR 减均值，必须把它作为独立输入变体重新训练、校准和验收，不能与 RGB 结果合并比较。

### 5.2 矩形训练链路

当前 RetinaFace 训练入口主要按正方形工作：

- `config.py` 的 `image_size` 是单个整数；
- `Augmentation` 默认生成正方形；
- `train.py` 的 `PriorBox` 训练入口传入 `(size, size)`；
- `ValidationResize` 也是正方形 letterbox；
- 训练日志中的 AP50 主要对应 320×320 训练验证尺度。

新结构需要增加并验证矩形训练链路：

1. 训练目标尺寸固定为 `H=96, W=128`。
2. 使用部署一致的 4:3 等比缩放和居中补边，框和五点同时应用缩放与偏移。
3. 不把 120 张业务回归帧放入训练；训练仍使用 WIDER train，验证使用独立的 WIDER val。
4. Anchor 网格固定为 `12×16、6×8、3×4`。
5. `x` 坐标除以宽度 `W`，`y` 坐标除以高度 `H`。
6. 保持绝对像素 Anchor 尺寸：

```text
S8:  [8, 16]
S16: [32, 64]
S32: [128, 256]
```

不能根据 128×96 再次缩小 `min_sizes`。`PriorBox` 的尺寸顺序继续明确使用 `(height, width)`，避免把 `96×128` 写反。

首轮结构比较直接使用部署形状 128×96 训练和验证。B2 归因记录中，同一 B2 权重从 320×320 FP32 的 92.41% 降至 128×96 的 72.55%，小脸命中从 80/124 降至 38/124。新模型必须直接优化部署尺度，不能只凭 320×320 结果判断。

如果直接 128×96 从头训练收敛不足，再单独测试：

```text
320×320 预训练
    → 128×96 矩形微调
```

两种训练方式必须分开记录，不能混成一个结果。

## 6. 训练策略

### 6.1 第一轮只验证结构

新结构与 B3-B 旧权重形状不同，不能加载旧 B2、B3-A 或 B3-B PTH。已中断的旧 B2→B3-A→B3-B 作业也不续训。

第一轮固定 RetinaFace 原有监督，避免复制 SCRFD 的训练变量：

- fixed IoU `0.35` 匹配；
- CE 分类损失；
- HNM 开启；
- Smooth L1 框损失；
- Smooth L1 五点损失；
- `loc_weight=2.0`；
- SGD + Nesterov；
- EMA、AMP、梯度裁剪 10；
- 固定随机种子、batch、workers 和训练步数。

推荐用 10 至 20 轮短训先做候选排序。短训只能判断损失、正样本覆盖和早期收敛，不能作为最终达标结论。

首轮对照为：

```text
S3-Ref / S3-Lite
+ RetinaFace fixed matcher
+ CE/HNM
+ Smooth L1
+ 128×96 矩形训练
```

QFL、ATSS 和 DIoU 不进入首轮。SCRFD 的 `ATSS + QFL + DIoU` 属于另一套输出、匹配和损失实现，直接复制会同时改变多个变量。

### 6.2 第二轮单独比较定位损失

已核对本机 `RetinaFace-tiny/layers/modules/multibox_loss.py` 实现：

1. 当前 `--bbox-loss diou` 是用 decoded-box `_diou_loss` **直接替换** `F.smooth_l1_loss`，不是 `SmoothL1 + DIoU` 加项。
2. 当前 `_diou_loss` 直接在归一化坐标 `(x/W, y/H)` 上计算中心点距离平方与最小外接框对角线平方；在 `128×96` 矩形输入上，这会给横纵方向施加不同权重。

因此第二轮定位损失实验按以下规则执行：

- 选出结构后，从同一个 CE/HNM 检查点分支，明确比较**“原 SmoothL1” vs “替换为 decoded-box DIoU”**，不同时引入 CIoU。
- 如需测试 `SmoothL1 + DIoU` 加项，须另设独立 CLI 参数和固定权重，不得与替换实验混为一谈。
- 在矩形 `128×96` 输入上启用 DIoU 前，先将 `_diou_loss` 改为在像素坐标（或统一比例坐标）下计算中心距离项，消除长宽比失真。
- 结合 B3-C 历史教训，选型必须同时看 W8A8 指标和固定误检下的命中，不能只挑 FP32 mAP 提升的 checkpoint。

### 6.3 后续课程训练

如果 S3-Lite 的基础结构和 Smooth L1 版本通过主机门槛，再考虑沿用 B3 的课程训练：

```text
R0：CE + HNM
R1：QFL β=2 + HNM
R2：QFL β=2 + no-HNM
```

每个阶段都从上一阶段最佳 EMA 权重热启动，但重新创建优化器、调度器和 EMA 计数。不能从随机初始化直接运行 `QFL + no-HNM`。此前该做法 350 轮的最佳内部 AP50 只有 27.5696%，没有达到 B3-B 的 36.1124% 基准。

## 7. 评估协议

### 7.1 必须分开的指标

每个候选独立报告：

- 320×320 FP32，若执行该对照；
- 128×96 FP32；
- 128×96 主机 W8A8；
- CoreS3 W8A8；
- 官方 WIDER Easy/Medium/Hard；
- 固定回归集 AP50；
- AP75 和 mAP50–95；
- 固定阈值 `0.50` 下的命中和误检；
- 误检不超过 2 时的命中数和实际阈值；
- 小脸、中大脸和边缘目标分组命中；
- 五点定位误差以及 MFN128D 对齐识别结果。

当前 `RetinaFace-tiny/utils/validation.py` 的训练选择器主要提供 AP50。要验收 mAP50–95，必须增加独立、固定 IoU 阈值范围的评估入口，或复用已核对的外部评估器，不能把训练日志中的单一 AP50 当作定位精度结论。

- 短训阶段用于结构排序和排除明显回退，不拿最终验收门槛卡还没收敛的模型。
- 最终验收把 `≥90/194`、非小脸 `≥57/70`、`≤2 FP` 放在**同一个锁定分数阈值**下核验；在 120 帧上扫描“≤2 FP 最多能命中多少”只作为诊断指标，不能当作盲测成绩。
- 五点误差须另用带有关键点标注的数据集评估，并抽查五点对齐后的 MobileFaceNet 输入质量；检测框分数过线不能代替关键点与下游识别验收。

### 7.2 数据隔离

- WIDER train：只用于训练。
- WIDER val：用于固定验证和模型选择协议，按现有记录使用。
- 256 张校准图：只用于 ESP-PPQ 校准和 TQT，必须与业务回归图哈希隔离。
- 120 张业务回归帧：只用于历史回归评分；它们与 WIDER val 有重合，不能作为独立产品验收集，也不能用于调参。
- 新产品验收：另备与训练、校准和模型选择过程隔离的盲测集。

## 8. 导出与纯 W8A8 量化

### 8.1 导出前静态检查

候选模型首先在随机或短训权重上做结构导出，不把结构检查结果当作精度结果。必须验证：

- 输入固定为 `[1,3,96,128]`；
- 三层输出网格为 `12×16、6×8、3×4`；
- 九路输出形状为 `4/8/20`；
- 输出顺序与 RetinaFace 解码绑定一致；
- 所有内部卷积的输入、输出通道均为 16 的倍数；
- 不存在 MobileNetV2 的 1280 通道尾层；
- 不存在旧 FPN/SSH 多分支；
- 最大单张 INT8 输出激活不超过 48 KiB；
- MAC、参数、节点和 `.espdl` 预算均通过。

### 8.2 新图必须建立新的量化绑定

B3-B 的 ESP-PPQ 流程可以复用，但新图不能直接复用：

- `b3b_variable_order.json`；
- B3-B 的节点名；
- B3-B 的输出指数；
- B3-B 的 Add/Concat 刻度表；
- B3-B 的 ESP-DL 文件 SHA。

新模型应重新生成变量顺序、九路输出绑定、量化审计和工件清单。

首轮速度筛选用的简易 W8A8 配方（不跑 TQT）：

- 固定随机种子生成 S3-Ref / S3-Lite 权重；
- ESP-PPQ 1.3.11、纯 `ESPDL_S3_INT8`、对称 2 的幂次 scale、8 位权重与激活、平台规定的 20 位 bias；
- 使用简单校准（如 32/256 张 RGB 样本 MSE 或默认校准），关闭 Equalization，**不跑 TQT**，仅用于导出合法图并测量 stock ESP-DL 延迟、规划节点和 SRAM 落点。

后续精度定量化配方（进入精度筛选后再启用）：

- ESP-PPQ 1.3.11；
- 256 张独立校准图（按新分支 RGB 契约重新生成张量并登记 SHA-256，不复用 B3-B 的 BGR 张量）；
- MSE-256，关闭 Equalization；
- 按需叠加 batch=8 TQT；
- 全部算子使用 `ESPDL_S3_INT8`，不使用 INT16、混合精度或连续非二次幂 scale。

当候选接近 25 ms 或准备定型时，必须用短训后重新量化的成品再次上板复测，确认算子融合、规划节点和片内内存落点未发生变化。

## 9. CoreS3 验收流程

### 9.1 先做结构速度筛选（stock ESP-DL 3.3.14 四模型主表）

候选首轮必须在**未修改的 stock ESP-DL 3.3.14** 同一隔离探针、同一固定帧集下比较四模型：

| 模型 | 作用 |
|---|---|
| SCRFD 生产包 | 速度基准（stock ESP-DL） |
| B3-B 原始 ESP-DL | 旧结构基准（stock ESP-DL） |
| S3-Ref（固定种子随机权重、简易 W8A8） | SCRFD 式路径对照（stock ESP-DL） |
| S3-Lite（固定种子随机权重、简易 W8A8） | 主候选（stock ESP-DL） |

B3-B 在定制 TIE728 内核下的 62.824 ms（64 KiB）/ 59.421 ms（96 KiB）成绩另列为部署优化参考，不混入 stock ESP-DL 四模型对照表。

固定记录：

- 64 KiB（及 0 KiB 对照）下 `Model::run()` 中位数和 P95；
- 输入、中间特征图（S2 / S4 / S8 / S16 / S32 / Neck / Head）和输出实际落在内部 SRAM 还是 PSRAM，以及 `get_memory_info()` 统计；
- S2、S4、S8、S16、S32、Neck 和 Head 分层耗时（0 KiB 与 64 KiB 均采集）；
- planner 节点数量与 `.espdl` 体积；
- 内部内存余量和最大连续块；
- 同一模型、同一输入的主机 ESP-PPQ 与板端九路输出逐字节比对及 CRC32（CRC 仅用于核对同一模型、同一输入的一致性，不跨模型判对错）。

纯速度筛选使用固定种子随机权重与简易 W8A8，明确标记为“只用于延迟、内存落点和图结构筛选”，不用于精度结论。接近 25 ms 或准备定型时，须用短训后重新量化的成品复测。

### 9.2 再做最终精度板测

只有同时通过主机 FP32、主机 W8A8 和结构预算的候选，才进行 CoreS3 精度回放：

1. 核对 ESP-DL 文件 SHA-256；
2. 核对输入 CRC 和九路输出 CRC；
3. 核对主机与板端 TP/FP 曲线；
4. 测固定阈值 `0.50`；
5. 测 ≤2 FP 操作点；
6. 测小脸、中大脸、边缘分组；
7. 测五点对齐与 MFN128D 识别；
8. 测 64 KiB 单核延迟；
9. 临时板测结束后恢复留机应用并核验保护区。

任何新刷写都需要重新核对设备状态并取得单独授权。当前方案只涉及训练和离线结构验证，不授权自动刷写正式设备。

## 10. 准入门槛

### 10.1 结构门槛

| 项目 | 门槛 |
|---|---:|
| 128×96 总 MAC | ≤13.5M，目标 10M 至 12M |
| `.espdl` 体积 | ≤200 KiB |
| 任意单层输出激活 | ≤48 KiB |
| 非 16 对齐内部卷积 | 0 |
| ESP-DL 规划节点 | ≤70 |
| CoreS3 内部预算 | 64 KiB 档必须成功运行 |

### 10.2 精度门槛

在固定回归集上先报告历史回归结果，再用独立盲测集做产品验收：

- 在**同一个锁定分数阈值**下同时满足：误检 ≤2、命中 ≥90/194、非小脸命中 ≥57/70（120 帧上扫描“≤2 FP 最大命中”仅作诊断，不作盲测成绩）；
- AP50 ≥72.5%；
- mAP50–95 ≥39.0%；
- 小脸召回不能明显低于 SCRFD；
- 五点误差在有关键点标注的数据集上单独评估，并抽查五点对齐后的 MobileFaceNet 输入与 MFN128D 识别一致性（检测框指标不代替此项）。

历史主门槛仍保留作最低对照：AP50 ≥72.09%、命中 ≥86/194。挑战目标 AP50 ≥74.25%、命中 ≥92/194 不因为结构改造而取消。

### 10.3 板端门槛

- 64 KiB 内部 SRAM；
- 单核 `Model::run()` 中位数 ≤25 ms；
- 理想目标接近或优于 SCRFD-tiny 的 22.611 ms；
- 主机和板端九路输出逐项绑定，允许的数值和后处理差异按现有协议单独记录。

## 11. 推荐执行顺序

```text
【阶段一：当前已批准 — 结构与速度筛选】
1. 锁定 SCRFD/B3-B 交付模型、源码 provenance、graph binding、stock ESP-DL 3.3.14 副本和板测日志
2. 实现 S3-Ref (S4=64)、S3-Lite (S4=48)，不修改现有 B3-B 文件和历史工件
3. 用固定种子随机权重做前向形状、504 Anchor、九路输出、静态 MAC/参数/激活审计与单图预处理/输入 exponent 对齐检查
4. 导出 ONNX 并用简易 W8A8（不跑 TQT）导出 .espdl，完成 FP32→PPQ 九路核对与图审计
5. 在 stock ESP-DL 3.3.14 单核 64 KiB（含 0 KiB 对照）下完成 SCRFD / B3-B / S3-Ref / S3-Lite 四模型板测、分层耗时、SRAM 落点与输出 CRC 核验，并恢复留机固件
6. 交付阶段一报告并按热点决策：
   - S3-Lite ≤25 ms → 进入阶段二（128×96 矩形短训）
   - 明显超标且慢在 S4 → 再试 S4=32
   - 主要慢在 S2 或 Neck → 不盲砍 S4，先针对 S2/Neck 调结构

【阶段二：需阶段一通过后再推进 — 短训、定位对比与完整验收】
7. 补齐 128×96 矩形训练、验证与 PriorBox，并用单张已知颜色/框/五点图复核训练与板端契约
8. 用 CE + HNM + fixed matcher + Smooth L1 短训排序；接近 25 ms 或定型前用短训后重定量化成品复测板端速度与 SRAM 落点
9. 若 FP32 高 IoU 仍掉，在像素/统一比例坐标下单独对比「原 SmoothL1 vs 替换为 decoded-box DIoU」（不混 CIoU，如需加项另设参数与权重）
10. 胜出结构完整训练（必要时按课程阶段引入 QFL/HNM），用新 RGB 校准张量跑 MSE-256 + TQT、关键点与 MFN128D 对齐抽查及独立盲测验收
```

首轮不排长训，不同时引入 DIoU、QFL、ATSS、TQT，也不默认训练 S4=32。只有当 S3-Lite 板端明显超过 25 ms 且分层耗时确认瓶颈在 S4 时，才把 S4=32 作为后续压缩对照。

## 12. 参考资料

- [RetinaFace-tiny B3-B 选型与实板报告](../reports/w8a8_20261214.md)
- [B3-B 训练、导出和量化复现手册](b3b_reproduction.md)
- [B3-B 架构和约束说明](retinaface_mv2_0_35_b.md)
- [B2 监督修复和训练前检查](retinaface_mv2_0_35_b2.md)
- [B2 掉分与量化归因](../reports/b2_stage_attribution.md)
- [SCRFD-tiny W8A8 复现手册](../../../espressif/espdl_poc/experiments/scrfd_tiny_ft320/REPRODUCE.md)
- [SCRFD/B3-B CoreS3 速度与 TIE728 Profile](../../../espressif/espdl_poc/experiments/retinaface_b3b_tqt/board_bench/RESULT.md)
- [SCRFD 交付图绑定](../../../espressif/espdl_poc/experiments/scrfd_tiny_ft320/validation/esp32s3/graph_binding.json)

本文件只记录方案和已核对的基线，不表示 S3-Ref、S3-Lite 已经训练、量化、上板或达到门槛。
