# RetinaFace-MV2-0.35 实验 B：架构、约束与验证入口

**CoreS3 已选定 [B3-B TQT](../reports/w8a8_20261214.md)**。本页保留原实验的架构与对照条件。B2 修正监督和匹配，B3-A 改用 QFL，B3-B 再关闭难负样本挖掘。训练、导出和量化见[三阶段复现手册](b3b_reproduction.md)，权重和实测结果以选型报告为准。

---

## 网络与实验设计

### 1. 项目目标

基于 [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)，在 ESP32-S3 上实现轻量级人脸检测与五点定位。原方案目标版本为 ESP-DL 3.3.14；本次 CoreS3 双模型回放使用 ESP-DL 3.3.13。

#### 初始对照基准
测试条件：CoreS3，`128x96` 输入，同一批 120 张业务测试图、194 个有效人脸标注，每组最多允许 2 次误检。

| 模型 | INT8 命中 | AP50 | MACs |
| :--- | :--- | :--- | :--- |
| SCRFD-tiny（历史基线） | 86 / 194 | 72.09% | 13.52M |
| YuNet | 85 / 194 | 64.03% | 10.33M |
| RetinaFace MV1-0.25 | 47 / 194 | 40.61% | 29.43M |
| RetinaFace MV2 | 88 / 194 | 70.69% | 157.24M |

RetinaFace MV2 已验证具备良好的检测精度与 INT8 量化稳定性。本实验目标是保留 MV2 的检测与量化特性，通过 Backbone 与 Neck 轻量化显著降低计算量。

#### 原实验 B 的控制变量

- 首轮沿用原有 `MultiBoxLoss` 和 Anchor 匹配。后续更改见 [B2 监督修复](retinaface_mv2_0_35_b2.md) 和 [B3-B 训练记录](../reports/w8a8_20261214.md)，框和五点的编码方式保持不变。
- 不进行知识蒸馏、不进行自动结构化剪枝。
- 不将所有激活函数替换为 `ReLU6`。
- 不修改为 `128x96` 矩形训练。
- 不删除 Stride 8 检测层，不删除五点关键点输出。

---

### 2. 网络结构

新增网络名称：`mobilenet_v2_0.35`

| 模块 | 配置 |
| :--- | :--- |
| Backbone | MobileNetV2-0.35（真实截断 `features[18]`） |
| FPN 输入通道 | `[16, 32, 112]` |
| FPN 输出通道 | `32` |
| SSH 输出通道 | `32`（三个检测尺度各 1 个） |
| 检测尺度 | Stride 8、16、32 |
| Anchor 数量 | 每个位置 2 个 |
| 输出维度 | 分类 2 维、BBox 4 维、Landmark 10 维（五点） |

#### 2.1 Backbone
直接复用上游 `models/backbones/mobilenetv2.py` 中的 `mobilenet_v2(pretrained=False, width_mult=0.35)`，**不引入 `torchvision` 实现**，避免出现两套网络定义及权重不一致。

| 特征层 | Stride | 输出通道 (`width_mult=0.35`) | 处理方式 |
| :--- | :--- | :--- | :--- |
| `features[6]` | 8 | 16 | 提取输出 |
| `features[13]` | 16 | 32 | 提取输出 |
| `features[17]` | 32 | 112 | 提取输出 |
| `features[18]` | 32 | 1280 | **彻底删除** |

**截断校验要求**：上游 `IntermediateLayerGetterByIndex.forward()` 会遍历完整的 `self.features`。即使只提取 `[6, 13, 17]`，仍会继续执行 `features[18]`。必须在构造特征提取器前执行真实截断：
```python
backbone.features = nn.Sequential(*list(backbone.features.children())[:18])
```
并在验证脚本中确认执行图与 ONNX 中不存在 1280 通道卷积层。

#### 2.2 FPN
修改 `models/common.py`，输入通道为 `[16, 32, 112]`，输出通道为 `32`。保留上游三层 `1x1` 映射、两层自顶向下上采样、两次特征图相加及两层 `3x3` 融合卷积。本阶段不替换为 `DPUnit`。

#### 2.3 SSH
保留上游三分支（`3x3`、`5x5`、`7x7`）普通卷积结构，输出通道 `32`。先验证通道缩减后的精度基线，后续再根据 CoreS3 真机 Profile 决定是否替换为深度可分离卷积。

#### 2.4 激活函数（含 ESP-DL 融合优化）
- **Backbone**：保留 MobileNetV2 原生 `ReLU6`。
- **FPN 与 SSH**：上游 `models/common.py` 原逻辑为 `leaky = 0.1 if out_channels <= 64 else 0`。原版 MV2（128 通道）实际为 `slope=0`（即 ReLU）；缩减到 32 通道后会隐式切换为 `leaky=0.1`，改变激活行为。
- **实现修订**：新增显式配置 `fpn_activation_slope=0.0`、`ssh_activation_slope=0.0`。**当 `slope == 0.0` 时，必须直接实例化 `nn.ReLU(inplace=True)`（`SSH.forward` 对应调用 `F.relu(out, inplace=True)`），禁止实例化 `nn.LeakyReLU(0.0)`**。数学上与 `negative_slope=0.0` 完全等价，同时确保 ONNX 导出标准 `Relu` 节点，避免 ESP-DL 走 `LeakyRelu` 8-bit LUT 查表并保留 `Conv + ReLU` 算子融合。

---

### 3. 模型配置

以 [config.py](../config.py) 中的 `cfg_mnet_v2_035` 为准，命令行网络名为 `mobilenet_v2_0.35`。训练尺寸、Anchor、特征层、激活和裁剪参数统一从该配置读取。B3-B 的训练轮数与损失由训练参数指定。

---

### 4. `models/retinaface.py` 修改

1. **Backbone 与层提取器**：
   - 在 `build_backbone()` 增加 `mobilenet_v2_0.35` 分支（`width_mult=0.35, pretrained=False` 并截断 `features[:18]`）。
   - 修改 `get_layer_extractor()`，改为从 `cfg['return_layers']` 读取，取消 `[6, 13, 18]` 硬编码。
2. **FPN 输入通道**：将原先对 MobileNetV2 硬编码的 `[32, 96, 1280]` 改为读取 `cfg['fpn_in_channels']`，同时保持原有其他网络配置兼容。
3. **输出 Head 与 `export_espdl` 开关**：
   - 初始化增加 `export_espdl=False`，完全保留原有训练和普通 `eval()` 的返回值格式。
   - 仅当 `export_espdl=True` 时进入 9 路独立导出分支，直接调用上游实际成员名称（`self.class_head.class_head[i]`、`self.bbox_head.bbox_head[i]`、`self.landmark_head.landmark_head[i]`），不执行 `Permute`、`View`、`Concat`、`Softmax`：

```python
if self.export_espdl:
    outputs = []
    for i, feature in enumerate(features):
        cls = self.class_head.class_head[i](feature)
        bbox = self.bbox_head.bbox_head[i](feature)
        landm = self.landmark_head.landmark_head[i](feature)
        outputs.extend([cls, bbox, landm])
    return tuple(outputs)
```

固定输出顺序：`cls_s8`, `bbox_s8`, `landm_s8`, `cls_s16`, `bbox_s16`, `landm_s16`, `cls_s32`, `bbox_s32`, `landm_s32`。

---

### 5. FPN 静态上采样

修改 `models/common.py`，为 `FPN` 增加 `static_upsample=False`（由 `export_espdl` 透传）：
- **训练及普通 PyTorch 推理**：保留 `F.interpolate(output3, size=output2.shape[2:], mode="nearest")`。
- **ESP-DL 导出模式**：使用 `F.interpolate(output3, scale_factor=2, mode="nearest")`（两次上采样一致）。

`320x320` 与 `128x96` 的宽高均为 32 的整数倍，三层特征图严格满足 2 倍比例关系。

---

### 6. 训练与标注

1. **训练尺寸与小脸监督**：训练输入为 `320x320`。从 B2 开始关闭短边过滤（`scale_min_face_size=False`），保留小脸标注。8 px 是最小 Anchor 尺寸，不是丢弃标注的阈值。
2. **预处理**：严格沿用上游与 CoreS3 一致的预处理——**OpenCV BGR，减均值 `[104, 117, 123]`，不除以 255**。
3. **数据集与标注转换**：
   - 复用 WIDER FACE 训练集与五点关键点标注；如由 SCRFD 标注转换，编写独立转换脚本，不修改原始标注。
   - `label.txt` 每图以 `# image_path` 开头，每行一张人脸，实际包含 **19 个核心字段**（`x, y, w, h` 共 4 个 + 5 点 `(x, y, visibility)` 共 15 个），标准文件末尾带 1 个 `blur` 共 **20 个字段**。严格对齐 `utils/dataset.py` 切片索引及无关键点标记（`label[4] < 0`，通常为 `-1.0`）。
   - 120 张回归图与 WIDER val 有重合。业务帧只用于评分，不参与训练、校准、TQT 参数更新或调参。
4. **训练差异**：B2 从头训练 250 轮。B3-A 由 B2 最佳 EMA 热启动，使用 QFL（β=2）和 7:1 HNM；B3-B 由 B3-A 最佳 EMA 热启动，关闭 HNM。两段各训练 50 轮，使用固定匹配与 Smooth L1 框损失，以内部 AP50 选择最佳 EMA。

---

### 7. Anchor 与 `128x96` 部署适配

| Stride | `320x320` 特征图 | `128x96` 特征图 | `min_sizes`（绝对像素） |
| :--- | :--- | :--- | :--- |
| 8 | `40x40` | `12x16` | `[8, 16]` |
| 16 | `20x20` | `6x8` | `[32, 64]` |
| 32 | `10x10` | `3x4` | `[128, 256]` |

- `PriorBox` 的 `image_size` 参数顺序为 `(height, width)`，`128x96` 部署必须传入 `(96, 128)`。
- 卷积感受野绑定绝对像素步长，`128x96` 部署必须沿用与 `320x320` 相同的绝对像素 `min_sizes = [[8, 16], [32, 64], [128, 256]]`，不可再按比例缩小。
- Anchor 覆盖率检查脚本**必须在经过 `Augmentation` 后的实际训练 Batch 上运行**，同时验证 `128x96` 部署尺寸。

---

### 8. ONNX 导出与一致性验证

修改 `scripts/onnx_export.py`，支持固定 `--height` 和 `--width`，使用 `export_espdl=True` 分别导出：
- `retinaface_mv2_035_320.onnx`（输入 `[1, 3, 320, 320]`）
- `retinaface_mv2_035_128x96.onnx`（输入 `[1, 3, 96, 128]`）

使用 `opset_version=18`、`do_constant_folding=True`，并在 PyTorch 2.6+ 显式传入 `dynamo=False`。导出后执行下文 `scripts/verify_onnx_9out.py` 完成静态图体检与 PyTorch `model.eval()` 逐项数值一致性验证。

---

### 9. ESP-PPQ INT8 量化流程

ESP32-S3 使用纯 W8A8：权重和激活 8 位，偏置按平台规则为 20 位。选定方案为 256 张独立校准图、MSE、关闭 Equalization，再执行 batch=8 的 TQT。按名称核对九个输出和各自指数，检查 Add、Concat 的刻度对齐。见 [校准与实板记录](../reports/w8a8_20261214.md)。

---

### 10. 评估方案与验收标准

#### 5 阶段对比测试矩阵
| 阶段 | 输入尺寸 | 精度 | 测试环境 |
| :--- | :--- | :--- | :--- |
| 训练验证 | `320x320` | FP32 | 独立验证集（PC） |
| PC 业务测试（训练尺度） | `320x320` | FP32 | 120 张业务测试集（PC） |
| PC 业务测试（部署尺度） | `128x96` | FP32 | 120 张业务测试集（PC） |
| 量化仿真业务测试 | `128x96` | INT8 | 120 张业务测试集（ESP-PPQ） |
| 真机实测 | `128x96` | INT8 | 120 张业务测试集（CoreS3） |

- 严格区分两组 SCRFD-tiny 基准：历史固件（`86/194`, `72.09%`）与重新校准实验（`92/194`, `74.25%`）。
- 最终验收目标（`128x96`、INT8、最多 2 次误检）：
  - **第一目标**：命中 $\ge 86/194$，AP50 $\ge 72.09\%$；
  - **挑战目标**：命中 $\ge 92/194$，AP50 $\ge 74.25\%$；
  - **专项验收**：五点关键点单独评估，且可稳定驱动 CoreS3 现有 **MFN128D** 完成人脸对齐与特征识别。
- 资源 Profile 重点：理论估算约 `303K` 参数、`17.3M` MACs（`128x96`）；真机实测重点统计 SSH 三个普通 `3x3` 卷积分支（尤其是 Stride 8 `12x16`）的耗时与峰值 SRAM 占比。

---

### 11. 原实验交付清单

以下是原计划的交付范围。B3-B 的实际工件及 SHA-256 见[选型报告](../reports/w8a8_20261214.md)。
1. 训练源码，含小脸监督和激活函数实现；
2. `mobilenet_v2_0.35` 配置及多脚本 CLI 注册；
3. `320x320` 训练脚本及复现命令（含独立验证集与最佳权重保存）；
4. Anchor 覆盖率检查脚本（`scripts/check_anchors.py`）；
5. 训练权重及独立验证集评估报告；
6. `retinaface_mv2_035_320.onnx` 与 `retinaface_mv2_035_128x96.onnx`；
7. 9 路 ONNX 输出一致性测试脚本（`scripts/verify_onnx_9out.py`）及通过日志；
8. ESP-PPQ INT8 量化脚本；
9. 逐层量化误差与精度对比报告；
10. CoreS3 真机部署记录、性能 Profile 及 MFN128D 对齐识别测试结果；
11. `README.md` 开发、训练、量化与复现说明。

---

## 验证脚本

| 检查项 | 使用的源码 | 核对内容 |
|---|---|---|
| 训练增强与部署 Anchor | [check_anchors.py](../scripts/check_anchors.py) | `train_aug` 查看 8 px Anchor 正样本；`deploy_128x96` 核对三层共 504 个 Anchor。 |
| B2 小脸监督 | [check_small_face_replay.py](../scripts/check_small_face_replay.py) | 按 [B2 记录](retinaface_mv2_0_35_b2.md) 对比错误背景与 Ignore。 |
| 九头 ONNX 一致性 | [verify_onnx_9out.py](../scripts/verify_onnx_9out.py) | 同一权重、随机输入和真实验证图，`rtol=0, atol=1e-5`。解码像素误差与 NMS 选择单独记录。 |

[Docker 流程](retinaface_mv2_0_35_docker.md)第 4、6 节提供调用示例。直接使用仓库中的脚本，避免旧版校验逻辑与当前训练代码不一致。
