# RetinaFace-MV2-0.35 实验B开发实施方案与验证脚本（定稿版）

> **开发策略说明**：本方案直接在 Fork 仓库的 `main` 分支进行开发与阶段性提交，不额外创建特性分支。
> **核心工程修订汇总**：
> 1. `models/common.py` 在 `activation_slope == 0.0` 时显式实例化 `nn.ReLU`（替代 `LeakyReLU(0.0)`），确保 ONNX 导出标准 `Relu` 并在 ESP-DL 中触发 `Conv + ReLU` 算子融合；
> 2. `utils/transform.py` 的小脸过滤阈值随 `320x320` 训练尺寸从 `16px` 同步缩放至 `8px`，防止 Stride 8 的 `8px` Anchor 拿不到正样本；
> 3. 明确 `128x96` 部署沿用绝对像素 `min_sizes = [[8, 16], [32, 64], [128, 256]]` 与 `image_size = (96, 128)`；
> 4. `pretrain=False` 从头训练增加前期收敛监控与 `lr=1e-2 + 5 Epoch Warmup` 对照兜底机制；
> 5. 更正 `label.txt` 单行字段为 19/20 个并严格对齐上游切片索引；
> 6. ONNX 导出显式传入 `dynamo=False` 并校验静态 `Resize`。

---

## 第一部分：实验B开发实施方案

### 1. 项目目标

基于上游仓库 `https://github.com/yakhyo/retinaface-pytorch`，Fork 后直接在 `main` 分支开发适用于 **ESP32-S3 / ESP-DL 3.3.14 / ESP-PPQ** 的轻量级 RetinaFace。本阶段仅实施**实验B**，不开发完整 MV2 实验A，也不引入实验C的知识蒸馏。

#### 当前性能基准
测试条件：CoreS3，`128x96` 输入，同一批 120 张业务测试图、194 个有效人脸标注，每组最多允许 2 次误检。

| 模型 | INT8 命中 | AP50 | MACs |
| :--- | :--- | :--- | :--- |
| SCRFD-tiny（现用固件） | 86 / 194 | 72.09% | 13.52M |
| YuNet | 85 / 194 | 64.03% | 10.33M |
| RetinaFace MV1-0.25 | 47 / 194 | 40.61% | 29.43M |
| RetinaFace MV2 | 88 / 194 | 70.69% | 157.24M |

RetinaFace MV2 已验证具备良好的检测精度与 INT8 量化稳定性。本实验目标是保留 MV2 的检测与量化特性，通过 Backbone 与 Neck 轻量化显著降低计算量。

#### 本阶段不做的事情（严格控制变量）
- 不修改原有 `MultiBoxLoss`、Anchor 匹配算法、BBox 与 Landmark 编码方式。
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

### 3. `config.py` 修改

遵循上游实际配置字段命名（`epochs`、`milestones`、`image_size`、`pretrain`、`return_layers`、`out_channel`），不引入上游未使用的 `epoch`、`decay1`、`decay2`、`gpu_train` 等字段：

```python
cfg_mnet_v2_035 = {
    'name': 'mobilenet_v2_0.35',
    'min_sizes': [
        [8, 16],
        [32, 64],
        [128, 256]
    ],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,

    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],

    'image_size': 320,
    'pretrain': False,

    'return_layers': [6, 13, 17],
    'fpn_in_channels': [16, 32, 112],
    'out_channel': 32,

    'fpn_activation_slope': 0.0,
    'ssh_activation_slope': 0.0,
}
```

同步修改：
1. 在 `get_config()` 注册 `"mobilenet_v2_0.35": cfg_mnet_v2_035`。
2. 在 `train.py`、`detect.py`、`evaluate_widerface.py`、`scripts/onnx_export.py` 的 `--network` 参数 `choices` 中增加 `'mobilenet_v2_0.35'`。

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

### 6. 训练流程与关键防坑修订

1. **训练尺寸与小脸阈值修订（必改）**：
   - 训练尺寸固定为 `320x320`，沿用上游 `WiderFaceDetection` 与 `Augmentation(cfg['image_size'], rgb_mean)`。
   - 检查 `utils/transform.py`（约第 61 行）硬编码的最小人脸像素过滤阈值（原针对 640 输入为 `16px`），改为随 `img_dim` 等比缩放：
     ```python
     min_face_size = max(1, int(round(16 * self.img_dim / 640)))  # 320 输入下为 8 像素
     ```
     避免 `8px ~ 15px` 人脸在数据增强阶段被丢弃导致 `8px` Anchor 饿死。
2. **预处理**：严格沿用上游与 CoreS3 一致的预处理——**OpenCV BGR，减均值 `[104, 117, 123]`，不除以 255**。
3. **数据集与标注转换**：
   - 复用 WIDER FACE 训练集与五点关键点标注；如由 SCRFD 标注转换，编写独立转换脚本，不修改原始标注。
   - `label.txt` 每图以 `# image_path` 开头，每行一张人脸，实际包含 **19 个核心字段**（`x, y, w, h` 共 4 个 + 5 点 `(x, y, visibility)` 共 15 个），标准文件末尾带 1 个 `blur` 共 **20 个字段**。严格对齐 `utils/dataset.py` 切片索引及无关键点标记（`label[4] < 0`，通常为 `-1.0`）。
   - 严禁将最终 120 张业务测试图混入训练集或验证集。
4. **权重与 Loss**：`pretrain=False` 独立监督训练；完整保留 `layers/modules/multibox_loss.py`。
5. **超参与从头训练收敛监控**：
   - 基准参数：`epochs=250`，`milestones=[190, 220]`，`batch_size=32`，SGD（`momentum=0.9`，`weight_decay=5e-4`），首轮沿用上游默认学习率建立基准，并增加独立验证集评估及 `best.pth` 保存。
   - 收敛兜底：上游默认 `lr=1e-3` 面向预训练微调；若前 30~50 Epoch Loss 下降偏缓或 100 Epoch 验证集 AP50 明显偏低，单独起一组 **`lr=1e-2` + 5 Epoch 线性 Warmup** 对照实验（不改优化器、Loss 和结构）。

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

Target 为 `ESP32-S3`，输入 `retinaface_mv2_035_128x96.onnx`。校准集使用独立代表性样本，预处理严格一致（BGR、减 `[104, 117, 123]`、不除 255）。按以下顺序消融（禁止一开始全 Head 设 INT16）：
1. 默认 KL 量化建立 INT8 基线；
2. 开启 Layerwise Equalization；
3. 视当前 ESP-PPQ 版本支持情况测试 TQT；
4. 运行 `layerwise_error_analyse` 逐层误差分析，分别评估分类、BBox、Landmark Head 敏感度；
5. 核对 9 路独立输出的实际量化 scale，必要时仅对最敏感局部层开启 `ESPDL_INT16`。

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

- 严格区分两组 SCRFD-tiny 基准：现用固件（`86/194`, `72.09%`）与重新校准实验（`92/194`, `74.25%`）。
- 最终验收目标（`128x96`、INT8、最多 2 次误检）：
  - **第一目标**：命中 $\ge 86/194$，AP50 $\ge 72.09\%$；
  - **挑战目标**：命中 $\ge 92/194$，AP50 $\ge 74.25\%$；
  - **专项验收**：五点关键点单独评估，且可稳定驱动 CoreS3 现有 **MFN128D** 完成人脸对齐与特征识别。
- 资源 Profile 重点：理论估算约 `303K` 参数、`17.3M` MACs（`128x96`）；真机实测重点统计 SSH 三个普通 `3x3` 卷积分支（尤其是 Stride 8 `12x16`）的耗时与峰值 SRAM 占比。

---

### 11. 开发交付要求（直接在 `main` 分支提交）

直接在 Fork 仓库 `main` 分支按里程碑清晰提交（例如 `feat: add mobilenet_v2_0.35 config and backbone`、`feat: add 9-out espdl export and verify scripts` 等），所有代码须经实际运行验证后交付以下 11 项内容：
1. 修改后的完整训练源码（含 `utils/transform.py` 8px 阈值与 `nn.ReLU` 实现）；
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

## 第二部分：核心验证脚本一 —— Anchor 覆盖率与解码检查

将以下脚本保存为仓库中的 **`scripts/check_anchors.py`**。
本脚本支持两种模式：
1. **`--mode train_aug`**：在真实 `WiderFaceDetection + Augmentation + DataLoader` 产出的训练 Batch 上统计 `320x320` Anchor 正样本覆盖率，专门用于验证 `utils/transform.py` 的 `8px` 阈值改造是否生效、以及 `8px` Anchor 是否吃到充足正样本；
2. **`--mode deploy_128x96`**：在验证集上模拟 `128x96`（`H=96, W=128`）部署，校验沿用绝对像素 `min_sizes` 时的特征图尺度、总 Anchor 数、正样本分布与 GT 最大 IoU 覆盖率，并同步执行 BBox 编解码闭环误差核验。

```python
#!/usr/bin/env python3
"""
RetinaFace-MV2-0.35 实验B：Anchor 正样本覆盖率与编解码验证脚本

用法示例：
1. 验证 320x320 训练 Augmentation 后的实际 Batch Anchor 覆盖率（重点检查 8px Anchor）：
   python scripts/check_anchors.py \
       --network mobilenet_v2_0.35 \
       --mode train_aug \
       --data-path ./data/widerface/train/label.txt \
       --num-batches 50 \
       --batch-size 32

2. 验证 128x96 (H=96, W=128) 部署尺寸在验证集上的 Anchor 覆盖率：
   python scripts/check_anchors.py \
       --network mobilenet_v2_0.35 \
       --mode deploy_128x96 \
       --data-path ./data/widerface/val/label.txt \
       --resize-mode stretch \
       --max-images 1000
"""

import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

# 确保从仓库根目录导入
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import get_config
from layers import PriorBox
from utils.box_utils import decode
from utils.dataset import WiderFaceDetection
from utils.transform import Augmentation


def point_form(boxes: torch.Tensor) -> torch.Tensor:
    """将 [cx, cy, w, h] 转换为 [xmin, ymin, xmax, ymax]"""
    return torch.cat(
        (boxes[:, :2] - boxes[:, 2:] / 2.0, boxes[:, :2] + boxes[:, 2:] / 2.0),
        dim=1,
    )


def center_size(boxes: torch.Tensor) -> torch.Tensor:
    """将 [xmin, ymin, xmax, ymax] 转换为 [cx, cy, w, h]"""
    return torch.cat(
        ((boxes[:, 2:] + boxes[:, :2]) / 2.0, boxes[:, 2:] - boxes[:, :2]),
        dim=1,
    )


def compute_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """计算两组 [xmin, ymin, xmax, ymax] 框的 IoU 矩阵，返回 [N, M]"""
    n = boxes_a.size(0)
    m = boxes_b.size(0)
    max_xy = torch.min(
        boxes_a[:, 2:].unsqueeze(1).expand(n, m, 2),
        boxes_b[:, 2:].unsqueeze(0).expand(n, m, 2),
    )
    min_xy = torch.max(
        boxes_a[:, :2].unsqueeze(1).expand(n, m, 2),
        boxes_b[:, :2].unsqueeze(0).expand(n, m, 2),
    )
    inter = torch.clamp(max_xy - min_xy, min=0.0)
    inter_area = inter[:, :, 0] * inter[:, :, 1]

    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])).unsqueeze(1).expand_as(inter_area)
    area_b = ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])).unsqueeze(0).expand_as(inter_area)
    union = area_a + area_b - inter_area
    return inter_area / torch.clamp(union, min=1e-8)


def encode_bboxes(matched_gt_xyxy: torch.Tensor, priors_cxcywh: torch.Tensor, variances) -> torch.Tensor:
    """与 RetinaFace MultiBoxLoss 一致的 BBox 编码，用于编解码闭环核对"""
    g_cxcy = (matched_gt_xyxy[:, :2] + matched_gt_xyxy[:, 2:]) / 2.0 - priors_cxcywh[:, :2]
    g_cxcy /= variances[0] * priors_cxcywh[:, 2:]
    g_wh = (matched_gt_xyxy[:, 2:] - matched_gt_xyxy[:, :2]) / priors_cxcywh[:, 2:]
    g_wh = torch.log(torch.clamp(g_wh, min=1e-8)) / variances[1]
    return torch.cat([g_cxcy, g_wh], dim=1)


def build_anchor_metadata(cfg: dict, image_size_hw: tuple):
    """
    为每个生成的 PriorBox 构建所属 (stride, anchor_min_size) 索引映射，
    用于精确统计每个尺度与每个具体 Anchor 尺寸（如 8px vs 16px）的正样本数量。
    """
    h, w = image_size_hw
    steps = cfg["steps"]
    min_sizes_list = cfg["min_sizes"]

    stride_info = []
    anchor_stride_tags = []
    anchor_size_tags = []

    for step, min_sizes in zip(steps, min_sizes_list):
        fh = math.ceil(h / step)
        fw = math.ceil(w / step)
        n_anchors = fh * fw * len(min_sizes)
        stride_info.append((step, fh, fw, len(min_sizes), n_anchors))
        for _ in range(fh * fw):
            for ms in min_sizes:
                anchor_stride_tags.append(step)
                anchor_size_tags.append(ms)

    return (
        stride_info,
        np.array(anchor_stride_tags, dtype=np.int32),
        np.array(anchor_size_tags, dtype=np.int32),
    )


def match_single_image(
    gt_boxes_norm: torch.Tensor,
    priors_xyxy: torch.Tensor,
    iou_threshold: float = 0.35,
):
    """
    复刻 RetinaFace MultiBoxLoss 的匹配规则：
    1. 每个 GT 强制匹配 IoU 最大的那个 Prior（best_prior_idx）；
    2. 每个 Prior 取最大 IoU 的 GT，若 IoU >= iou_threshold 则视为正样本。
    返回：
      - pos_prior_indices: 1D numpy int array（匹配为正样本的 prior 索引）
      - gt_max_ious: 1D numpy float array（每个 GT 匹配到的最高 IoU）
      - matched_gt_for_pos: 2D torch.Tensor（每个正样本对应的 GT xyxy）
    """
    if gt_boxes_norm.numel() == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), torch.empty((0, 4))

    overlaps = compute_iou_matrix(gt_boxes_norm, priors_xyxy)  # [num_gt, num_priors]
    best_prior_overlap, best_prior_idx = overlaps.max(dim=1)   # [num_gt]
    best_truth_overlap, best_truth_idx = overlaps.max(dim=0)   # [num_priors]

    # 强制保底匹配：确保每个 GT 至少有一个正样本 Prior
    best_truth_overlap = best_truth_overlap.clone()
    best_truth_idx = best_truth_idx.clone()
    best_truth_overlap.index_fill_(0, best_prior_idx, 2.0)
    for j in range(best_prior_idx.size(0)):
        best_truth_idx[best_prior_idx[j]] = j

    pos_mask = best_truth_overlap >= iou_threshold
    pos_indices = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
    matched_gt = gt_boxes_norm[best_truth_idx[pos_indices]]

    return (
        pos_indices.cpu().numpy(),
        best_prior_overlap.cpu().numpy(),
        matched_gt.cpu(),
    )


def parse_label_txt_for_deploy(label_txt: str, max_images: int = 1000):
    """读取 WIDER FACE label.txt（不依赖 DataLoader），用于 128x96 部署覆盖率统计"""
    label_path = Path(label_txt)
    if label_path.is_dir():
        label_path = label_path / "label.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"找不到标注文件: {label_path}")

    img_root = label_path.parent / "images"
    records = []
    cur_img = None
    cur_boxes = []

    with open(label_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if cur_img is not None:
                    records.append((cur_img, cur_boxes))
                    if max_images > 0 and len(records) >= max_images:
                        break
                rel_path = line[1:].strip()
                cur_img = str(img_root / rel_path) if not os.path.isabs(rel_path) else rel_path
                cur_boxes = []
            else:
                parts = [float(x) for x in line.split()]
                if len(parts) >= 4:
                    x, y, w, h = parts[0], parts[1], parts[2], parts[3]
                    if w > 1.0 and h > 1.0:
                        cur_boxes.append([x, y, x + w, y + h])

    if cur_img is not None and (max_images <= 0 or len(records) < max_images):
        records.append((cur_img, cur_boxes))
    return records


def resize_boxes_to_deploy(boxes_xyxy: np.ndarray, orig_h: int, orig_w: int, target_h: int, target_w: int, mode: str):
    """
    将原图像素框映射到目标部署尺寸（如 128x96），返回归一化 [0, 1] 的 xyxy。
    mode='stretch': 直接非等比缩放（与常见简单 Resize 一致）
    mode='letterbox': 等比缩放并居中/左上填充（此处演示居中 Letterbox）
    """
    boxes = boxes_xyxy.astype(np.float32).copy()
    if mode == "stretch":
        boxes[:, [0, 2]] /= float(orig_w)
        boxes[:, [1, 3]] /= float(orig_h)
    elif mode == "letterbox":
        scale = min(target_w / float(orig_w), target_h / float(orig_h))
        new_w, new_h = orig_w * scale, orig_h * scale
        pad_x = (target_w - new_w) / 2.0
        pad_y = (target_h - new_h) / 2.0
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] * scale + pad_x) / float(target_w)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] * scale + pad_y) / float(target_h)
    else:
        raise ValueError(f"不支持的 resize_mode: {mode}")

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, 1.0)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, 1.0)
    return boxes


def print_report(
    mode: str,
    image_size_hw: tuple,
    cfg: dict,
    stride_info: list,
    total_priors: int,
    num_images: int,
    all_gt_max_ious: list,
    all_gt_pixel_sizes: list,
    pos_count_by_stride: dict,
    pos_count_by_size: dict,
    decode_max_err: float,
    decode_samples: list,
    iou_threshold: float,
):
    h, w = image_size_hw
    gt_ious = np.array(all_gt_max_ious, dtype=np.float32)
    gt_sizes = np.array(all_gt_pixel_sizes, dtype=np.float32)
    total_pos = sum(pos_count_by_stride.values())

    print("=" * 72)
    print(f"[Anchor 覆盖率验证报告] 模式: {mode} | 网络: {cfg['name']} | 输入(H,W): ({h}, {w})")
    print("=" * 72)
    print("1. 各尺度特征图与 Anchor 数量：")
    for step, fh, fw, n_per_loc, n_total in stride_info:
        print(f"   - Stride {step:2d}: feature={fh:2d}x{fw:<2d} (HxW), anchors/loc={n_per_loc}, total={n_total}")
    print(f"   => 总 Anchor 数量: {total_priors}")

    print("\n2. 统计样本与 GT 人脸尺寸分布（输入像素 sqrt(w*h)）：")
    print(f"   - 统计图片数: {num_images} | 有效 GT 人脸总数: {len(gt_ious)}")
    bins = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 9999)]
    for lo, hi in bins:
        cnt = int(np.sum((gt_sizes >= lo) & (gt_sizes < hi)))
        pct = (100.0 * cnt / max(len(gt_sizes), 1))
        label = f"[{lo:3d}, {hi:3d}) px" if hi < 9999 else f"[>= {lo:3d}) px"
        print(f"   - {label:<14s}: {cnt:6d} ({pct:5.2f}%)")

    if mode == "train_aug":
        cnt_8_16 = int(np.sum((gt_sizes >= 8) & (gt_sizes < 16)))
        if cnt_8_16 == 0:
            print("   [CRITICAL WARNING] 8~16px 区间人脸数量为 0！请立即检查 utils/transform.py 是否仍残留 16px 硬编码过滤阈值！")

    print(f"\n3. GT 最大 IoU 分布（匹配阈值 = {iou_threshold}）：")
    if len(gt_ious) > 0:
        pct_ge_th = 100.0 * float(np.mean(gt_ious >= iou_threshold))
        pct_ge_50 = 100.0 * float(np.mean(gt_ious >= 0.50))
        q10, q25, q50, q75 = np.percentile(gt_ious, [10, 25, 50, 75])
        print(f"   - min={gt_ious.min():.4f}, p10={q10:.4f}, p25={q25:.4f}, median={q50:.4f}, mean={gt_ious.mean():.4f}, p75={q75:.4f}, max={gt_ious.max():.4f}")
        print(f"   - IoU >= {iou_threshold:.2f} 占比: {pct_ge_th:.2f}% | IoU >= 0.50 占比: {pct_ge_50:.2f}%")

    print("\n4. 各尺度 & 各 Anchor 尺寸正样本匹配数量：")
    for step in cfg["steps"]:
        cnt = pos_count_by_stride[step]
        pct = 100.0 * cnt / max(total_pos, 1)
        print(f"   - Stride {step:2d}: {cnt:7d} ({pct:5.2f}%)")
    print("   按具体 min_size 细分：")
    for ms_group in cfg["min_sizes"]:
        for ms in ms_group:
            cnt = pos_count_by_size[ms]
            pct = 100.0 * cnt / max(total_pos, 1)
            print(f"   - Anchor {ms:3d}px: {cnt:7d} ({pct:5.2f}%)")

    if mode == "train_aug" and pos_count_by_size.get(8, 0) < max(10, int(0.01 * total_pos)):
        print("   [WARNING] 8px Anchor 正样本占比偏低，请复核 utils/transform.py 过滤阈值与数据增强裁剪逻辑。")

    print("\n5. BBox 编解码闭环坐标对照（验证 decode 与 PriorBox 对齐）：")
    print(f"   - 全量正样本编解码最大绝对误差 (归一化坐标): {decode_max_err:.3e}")
    for idx, (gt_px, dec_px) in enumerate(decode_samples[:3]):
        print(
            f"   - 样例 {idx+1} GT(px)=[{gt_px[0]:.2f}, {gt_px[1]:.2f}, {gt_px[2]:.2f}, {gt_px[3]:.2f}] "
            f"-> Decode(px)=[{dec_px[0]:.2f}, {dec_px[1]:.2f}, {dec_px[2]:.2f}, {dec_px[3]:.2f}]"
        )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="RetinaFace Anchor 正样本覆盖率与解码校验")
    parser.add_argument("--network", type=str, default="mobilenet_v2_0.35", help="config.py 中的网络名")
    parser.add_argument("--mode", type=str, choices=["train_aug", "deploy_128x96"], default="train_aug")
    parser.add_argument("--data-path", type=str, required=True, help="label.txt 路径或其所在目录")
    parser.add_argument("--num-batches", type=int, default=50, help="train_aug 模式统计的 Batch 数")
    parser.add_argument("--batch-size", type=int, default=32, help="train_aug 模式的 Batch Size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=1000, help="deploy_128x96 模式最多统计的图片数")
    parser.add_argument("--resize-mode", type=str, choices=["stretch", "letterbox"], default="stretch")
    parser.add_argument("--iou-threshold", type=float, default=0.35, help="与 MultiBoxLoss 对齐的 IoU 阈值")
    args = parser.parse_args()

    cfg = get_config(args.network)
    if args.mode == "train_aug":
        img_h = img_w = int(cfg["image_size"])
    else:
        # 严格按照 (height, width) = (96, 128)
        img_h, img_w = 96, 128

    priorbox = PriorBox(cfg, image_size=(img_h, img_w))
    priors = priorbox.generate_anchors()  # [N, 4] cxcywh normalized
    priors_xyxy = point_form(priors)
    stride_info, anchor_stride_tags, anchor_size_tags = build_anchor_metadata(cfg, (img_h, img_w))

    assert priors.shape[0] == len(anchor_stride_tags), (
        f"PriorBox 实际生成数量 {priors.shape[0]} 与元数据推算数量 {len(anchor_stride_tags)} 不一致！"
    )

    pos_count_by_stride = {s: 0 for s in cfg["steps"]}
    pos_count_by_size = {ms: 0 for group in cfg["min_sizes"] for ms in group}
    all_gt_max_ious = []
    all_gt_pixel_sizes = []
    decode_max_err = 0.0
    decode_samples = []
    num_images = 0

    if args.mode == "train_aug":
        data_path = args.data_path
        if os.path.isdir(data_path):
            data_path = os.path.join(data_path, "label.txt")
        rgb_mean = (104, 117, 123)
        dataset = WiderFaceDetection(data_path, Augmentation(cfg["image_size"], rgb_mean))
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=dataset.collate_fn,
            drop_last=False,
        )

        for batch_idx, (_, targets) in enumerate(loader):
            if batch_idx >= args.num_batches:
                break
            for target in targets:
                num_images += 1
                if target.numel() == 0:
                    continue
                gt_boxes = target[:, :4].float().cpu()  # 归一化 [xmin, ymin, xmax, ymax]
                gt_w_px = (gt_boxes[:, 2] - gt_boxes[:, 0]) * img_w
                gt_h_px = (gt_boxes[:, 3] - gt_boxes[:, 1]) * img_h
                gt_sizes = torch.sqrt(torch.clamp(gt_w_px * gt_h_px, min=0.0)).numpy()
                all_gt_pixel_sizes.extend(gt_sizes.tolist())

                pos_idx, gt_max_iou, matched_gt = match_single_image(gt_boxes, priors_xyxy, args.iou_threshold)
                all_gt_max_ious.extend(gt_max_iou.tolist())

                if len(pos_idx) > 0:
                    for s in anchor_stride_tags[pos_idx]:
                        pos_count_by_stride[int(s)] += 1
                    for ms in anchor_size_tags[pos_idx]:
                        pos_count_by_size[int(ms)] += 1

                    # 编解码闭环核验
                    pos_priors = priors[pos_idx]
                    encoded = encode_bboxes(matched_gt, pos_priors, cfg["variance"])
                    decoded = decode(encoded, pos_priors, cfg["variance"])
                    err = float((decoded - matched_gt).abs().max().item())
                    decode_max_err = max(decode_max_err, err)
                    if len(decode_samples) < 3:
                        scale_vec = np.array([img_w, img_h, img_w, img_h], dtype=np.float32)
                        decode_samples.append(
                            (matched_gt[0].numpy() * scale_vec, decoded[0].numpy() * scale_vec)
                        )
    else:
        records = parse_label_txt_for_deploy(args.data_path, max_images=args.max_images)
        for img_path, raw_boxes in records:
            if not os.path.exists(img_path) or len(raw_boxes) == 0:
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]
            num_images += 1

            norm_boxes = resize_boxes_to_deploy(
                np.array(raw_boxes, dtype=np.float32),
                orig_h,
                orig_w,
                img_h,
                img_w,
                args.resize_mode,
            )
            gt_boxes = torch.from_numpy(norm_boxes)
            gt_w_px = (gt_boxes[:, 2] - gt_boxes[:, 0]) * img_w
            gt_h_px = (gt_boxes[:, 3] - gt_boxes[:, 1]) * img_h
            valid = (gt_w_px > 1.0) & (gt_h_px > 1.0)
            gt_boxes = gt_boxes[valid]
            if gt_boxes.numel() == 0:
                continue

            gt_sizes = torch.sqrt(torch.clamp(gt_w_px[valid] * gt_h_px[valid], min=0.0)).numpy()
            all_gt_pixel_sizes.extend(gt_sizes.tolist())

            pos_idx, gt_max_iou, matched_gt = match_single_image(gt_boxes, priors_xyxy, args.iou_threshold)
            all_gt_max_ious.extend(gt_max_iou.tolist())

            if len(pos_idx) > 0:
                for s in anchor_stride_tags[pos_idx]:
                    pos_count_by_stride[int(s)] += 1
                for ms in anchor_size_tags[pos_idx]:
                    pos_count_by_size[int(ms)] += 1

                pos_priors = priors[pos_idx]
                encoded = encode_bboxes(matched_gt, pos_priors, cfg["variance"])
                decoded = decode(encoded, pos_priors, cfg["variance"])
                err = float((decoded - matched_gt).abs().max().item())
                decode_max_err = max(decode_max_err, err)
                if len(decode_samples) < 3:
                    scale_vec = np.array([img_w, img_h, img_w, img_h], dtype=np.float32)
                    decode_samples.append(
                        (matched_gt[0].numpy() * scale_vec, decoded[0].numpy() * scale_vec)
                    )

    print_report(
        mode=args.mode,
        image_size_hw=(img_h, img_w),
        cfg=cfg,
        stride_info=stride_info,
        total_priors=priors.shape[0],
        num_images=num_images,
        all_gt_max_ious=all_gt_max_ious,
        all_gt_pixel_sizes=all_gt_pixel_sizes,
        pos_count_by_stride=pos_count_by_stride,
        pos_count_by_size=pos_count_by_size,
        decode_max_err=decode_max_err,
        decode_samples=decode_samples,
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()
```

---

## 第三部分：核心验证脚本二 —— 9 路 ONNX 静态图体检与 PyTorch 一致性校验

将以下脚本保存为仓库中的 **`scripts/verify_onnx_9out.py`**。
本脚本一次性完成 6 项硬性验收：
1. `onnx.checker.check_model` 通过与输入静态维度确认；
2. 9 路输出名称与形状精确对齐（`cls/bbox/landm` $\times$ `s8/s16/s32`）；
3. **计算图规范审查**：确认无 `LeakyRelu` 节点、无 `Shape/Gather` 动态算子链、无 `1280` 通道残留权重（证明 `features[18]` 已真实截断）、且所有 `Resize` 均为静态 2 倍上采样；
4. 精确还原 9 路输出为三尺度拼接后的 `(bbox, conf_softmax, landm)`；
5. 与原版 PyTorch `model.eval()` 逐项对比原始输出误差（容差 $\le 10^{-5}$）；
6. 完整跑通 `PriorBox + decode + decode_landmarks + nms`，校验端到端解码坐标、Anchor 顺序与类别顺序完全一致。

```python
#!/usr/bin/env python3
"""
RetinaFace-MV2-0.35 实验B：9 路独立 ONNX 输出静态体检与 PyTorch model.eval() 一致性测试

用法示例：
1. 校验 128x96 (H=96, W=128) 模型（使用随机输入 + 可选真实图片）：
   python scripts/verify_onnx_9out.py \
       --network mobilenet_v2_0.35 \
       --weights ./weights/mobilenet_v2_0.35_best.pth \
       --onnx ./weights/retinaface_mv2_035_128x96.onnx \
       --height 96 \
       --width 128 \
       --image ./assets/test.jpg

2. 校验 320x320 模型：
   python scripts/verify_onnx_9out.py \
       --network mobilenet_v2_0.35 \
       --weights ./weights/mobilenet_v2_0.35_best.pth \
       --onnx ./weights/retinaface_mv2_035_320.onnx \
       --height 320 \
       --width 320
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import get_config
from layers import PriorBox
from models import RetinaFace
from utils.box_utils import decode, decode_landmarks, nms


EXPECTED_OUTPUT_NAMES = [
    "cls_s8", "bbox_s8", "landm_s8",
    "cls_s16", "bbox_s16", "landm_s16",
    "cls_s32", "bbox_s32", "landm_s32",
]


def np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def reconstruct_from_9_outputs(raw_9_outputs: list):
    """
    将 9 路原始 4D NCHW 输出还原为与原版 RetinaFace.eval() 完全一致的张量：
      - bbox_regressions: [N, TotalAnchors, 4]
      - classifications (after softmax): [N, TotalAnchors, 2]
      - landmark_regressions: [N, TotalAnchors, 10]
    """
    assert len(raw_9_outputs) == 9, f"期望 9 路输出，实际为 {len(raw_9_outputs)}"
    cls_list, bbox_list, landm_list = [], [], []

    for scale_idx in range(3):
        cls_4d = raw_9_outputs[scale_idx * 3 + 0]     # [N, 2*2, H, W]
        bbox_4d = raw_9_outputs[scale_idx * 3 + 1]    # [N, 2*4, H, W]
        landm_4d = raw_9_outputs[scale_idx * 3 + 2]   # [N, 2*10, H, W]

        n = cls_4d.shape[0]
        # 与上游 ClassHead/BboxHead/LandmarkHead 严格一致：permute(0, 2, 3, 1).contiguous().view(N, -1, C)
        cls_list.append(cls_4d.transpose(0, 2, 3, 1).reshape(n, -1, 2))
        bbox_list.append(bbox_4d.transpose(0, 2, 3, 1).reshape(n, -1, 4))
        landm_list.append(landm_4d.transpose(0, 2, 3, 1).reshape(n, -1, 10))

    cls_logits = np.concatenate(cls_list, axis=1)
    bbox_reg = np.concatenate(bbox_list, axis=1)
    landm_reg = np.concatenate(landm_list, axis=1)
    cls_probs = np_softmax(cls_logits, axis=-1)
    return bbox_reg, cls_probs, landm_reg


def audit_onnx_graph(onnx_path: str, height: int, width: int):
    """执行 ONNX 静态检查、算子合规审计、features[18] 截断确认与静态 Resize 检查"""
    print("=" * 72)
    print(f"[Step 1] ONNX 静态结构与算子审计: {onnx_path}")
    print("=" * 72)

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print("  [PASS] onnx.checker.check_model 通过")

    graph = model.graph
    # 1. 输入静态维度校验
    assert len(graph.input) == 1, f"期望 1 个输入，实际为 {len(graph.input)}"
    in_dims = [
        d.dim_value if d.dim_value > 0 else d.dim_param
        for d in graph.input[0].type.tensor_type.shape.dim
    ]
    expected_in = [1, 3, height, width]
    assert in_dims == expected_in, f"输入维度不匹配！期望 {expected_in}，实际 {in_dims}"
    print(f"  [PASS] 输入张量静态维度正确: {graph.input[0].name} -> {in_dims}")

    # 2. 9 路输出名称与形状校验
    assert len(graph.output) == 9, f"期望 9 路输出，实际为 {len(graph.output)}"
    strides = [8, 16, 32]
    expected_shapes = []
    for s in strides:
        fh, fw = height // s, width // s
        expected_shapes.extend([
            [1, 4, fh, fw],
            [1, 8, fh, fw],
            [1, 20, fh, fw],
        ])

    for i, out in enumerate(graph.output):
        dims = [
            d.dim_value if d.dim_value > 0 else d.dim_param
            for d in out.type.tensor_type.shape.dim
        ]
        assert dims == expected_shapes[i], (
            f"第 {i} 路输出 {out.name} 形状不匹配：期望 {expected_shapes[i]}，实际 {dims}"
        )
        name_note = "OK" if out.name == EXPECTED_OUTPUT_NAMES[i] else f"名称非默认(期望 {EXPECTED_OUTPUT_NAMES[i]})"
        print(f"  [PASS] Output[{i}] {out.name:<10s} shape={dims} ({name_note})")

    # 3. 算子列表与禁用算子审计
    op_counts = {}
    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    print(f"  [INFO] 计算图算子统计: {dict(sorted(op_counts.items()))}")

    forbidden_ops = ["LeakyRelu", "Shape", "Gather", "NonZero", "Range", "Softmax"]
    hit_forbidden = [op for op in forbidden_ops if op in op_counts]
    assert not hit_forbidden, f"检测到禁止/非预期算子: {hit_forbidden}！请检查 nn.ReLU 替换与静态上采样逻辑。"
    print("  [PASS] 无 LeakyRelu / Softmax / 动态 Shape-Gather 算子链")

    # 4. 校验 features[18] (1280 通道) 确实被截断
    init_map = {init.name: list(init.dims) for init in graph.initializer}
    bad_1280 = [k for k, dims in init_map.items() if 1280 in dims]
    assert not bad_1280, f"检测到 1280 通道权重残留，features[18] 未彻底截断: {bad_1280[:5]}"
    print("  [PASS] 未发现 1280 通道权重，确认 Backbone 已彻底截断至 features[17]")

    # 5. 校验 Resize 节点使用静态 scales=[1, 1, 2, 2]
    const_map = {}
    for init in graph.initializer:
        const_map[init.name] = onnx.numpy_helper.to_array(init)
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const_map[node.output[0]] = onnx.numpy_helper.to_array(attr.t)

    resize_nodes = [n for n in graph.node if n.op_type == "Resize"]
    assert len(resize_nodes) == 2, f"期望 FPN 包含 2 个 Resize 节点，实际为 {len(resize_nodes)}"
    for idx, rnode in enumerate(resize_nodes):
        scales_name = rnode.input[2] if len(rnode.input) > 2 else ""
        sizes_name = rnode.input[3] if len(rnode.input) > 3 else ""
        assert sizes_name == "", f"Resize[{idx}] 仍在使用动态 sizes 输入 ({sizes_name})，请改用 scale_factor=2"
        assert scales_name in const_map, f"Resize[{idx}] 的 scales ({scales_name}) 不是静态常量！"
        scales_val = const_map[scales_name].tolist()
        assert np.allclose(scales_val, [1.0, 1.0, 2.0, 2.0]), f"Resize[{idx}] scales 异常: {scales_val}"
        print(f"  [PASS] Resize[{idx}] 使用静态常量 scales={scales_val}")


def decode_top_detections(loc, conf, landm, priors, cfg, img_h, img_w, conf_th=0.3, nms_th=0.4):
    """完整后处理（与 detect.py / onnx_inference.py 对齐）"""
    loc_t = torch.from_numpy(loc[0])
    conf_t = torch.from_numpy(conf[0])
    landm_t = torch.from_numpy(landm[0])

    boxes = decode(loc_t, priors, cfg["variance"])
    scale_box = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    boxes = (boxes * scale_box).numpy()

    scores = conf_t[:, 1].numpy()

    landms = decode_landmarks(landm_t, priors, cfg["variance"])
    scale_lm = torch.tensor([img_w, img_h] * 5, dtype=torch.float32)
    landms = (landms * scale_lm).numpy()

    inds = np.where(scores > conf_th)[0]
    if len(inds) == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0, 10), dtype=np.float32)

    boxes = boxes[inds]
    landms = landms[inds]
    scores = scores[inds]

    order = scores.argsort()[::-1]
    boxes = boxes[order]
    landms = landms[order]
    scores = scores[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
    keep = nms(dets, nms_th)
    return dets[keep], landms[keep]


def compare_pytorch_and_onnx(
    cfg: dict,
    weights_path: str,
    onnx_path: str,
    height: int,
    width: int,
    image_path: str = None,
    atol: float = 1e-4,
):
    print("\n" + "=" * 72)
    print("[Step 2] PyTorch model.eval() vs 9 路 ONNX 还原输出逐项数值对齐")
    print("=" * 72)

    # 加载原版 PyTorch 模型（export_espdl=False）
    pt_model = RetinaFace(cfg=cfg, export_espdl=False)
    if weights_path and Path(weights_path).exists():
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        pt_model.load_state_dict(state_dict, strict=True)
        print(f"  [INFO] 已加载权重: {weights_path}")
    else:
        raise FileNotFoundError(f"必须提供与 ONNX 对应的 PyTorch 权重文件: {weights_path}")
    pt_model.eval()

    # 准备测试输入（随机张量 + 可选真实图）
    test_cases = []
    rng = np.random.default_rng(42)
    rand_img = rng.uniform(-123.0, 151.0, size=(1, 3, height, width)).astype(np.float32)
    test_cases.append(("RandomTensor", rand_img))

    if image_path and Path(image_path).exists():
        raw_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        resized = cv2.resize(raw_bgr, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        resized -= np.array([104.0, 117.0, 123.0], dtype=np.float32)
        inp = resized.transpose(2, 0, 1)[np.newaxis, ...]
        test_cases.append((f"RealImage({Path(image_path).name})", inp))

    ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name
    priors = PriorBox(cfg, image_size=(height, width)).generate_anchors()

    for case_name, inp_np in test_cases:
        print(f"\n--- 测试用例: {case_name} ---")
        with torch.no_grad():
            pt_loc, pt_conf, pt_landm = pt_model(torch.from_numpy(inp_np))
        pt_loc = pt_loc.numpy()
        pt_conf = pt_conf.numpy()
        pt_landm = pt_landm.numpy()

        ort_9_outs = ort_sess.run(None, {input_name: inp_np})
        onnx_loc, onnx_conf, onnx_landm = reconstruct_from_9_outputs(ort_9_outs)

        for name, a, b in [
            ("BBox Reg", pt_loc, onnx_loc),
            ("Class Prob", pt_conf, onnx_conf),
            ("Landmark Reg", pt_landm, onnx_landm),
        ]:
            assert a.shape == b.shape, f"{name} 形状不一致: PyTorch={a.shape}, ONNX={b.shape}"
            max_abs = float(np.max(np.abs(a - b)))
            mean_abs = float(np.mean(np.abs(a - b)))
            status = "PASS" if max_abs <= atol else "FAIL"
            print(f"  [{status}] {name:<13s} shape={list(a.shape)} | max_abs_err={max_abs:.3e} | mean_abs_err={mean_abs:.3e}")
            assert max_abs <= atol, f"{name} 误差超限 ({max_abs:.3e} > {atol:.3e})！请核对 Permute/Concat/Anchor 顺序。"

        # 端到端解码后处理对比
        pt_dets, pt_lms = decode_top_detections(pt_loc, pt_conf, pt_landm, priors, cfg, height, width)
        ox_dets, ox_lms = decode_top_detections(onnx_loc, onnx_conf, onnx_landm, priors, cfg, height, width)
        assert pt_dets.shape == ox_dets.shape, (
            f"解码后检测框数量不一致: PyTorch={len(pt_dets)}, ONNX={len(ox_dets)}"
        )
        if len(pt_dets) > 0:
            det_err = float(np.max(np.abs(pt_dets - ox_dets)))
            lm_err = float(np.max(np.abs(pt_lms - ox_lms)))
            print(f"  [PASS] 端到端解码后处理一致 (检出 {len(pt_dets)} 张人脸): bbox_max_err={det_err:.3e} px, landm_max_err={lm_err:.3e} px")
            assert det_err < 1e-2 and lm_err < 1e-2, "端到端解码坐标偏差过大！"
        else:
            print("  [INFO] 当前阈值下双方均检出 0 张人脸（正常，随机噪声图无有效人脸），原始张量已完全一致。")

    print("\n" + "=" * 72)
    print("[ALL PASSED] 9 路独立 ONNX 模型结构与数值均与 PyTorch model.eval() 完全一致！")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="9 路 ONNX 静态体检与 PyTorch 一致性测试")
    parser.add_argument("--network", type=str, default="mobilenet_v2_0.35")
    parser.add_argument("--weights", type=str, required=True, help="PyTorch .pth 权重路径")
    parser.add_argument("--onnx", type=str, required=True, help="9 路输出 .onnx 文件路径")
    parser.add_argument("--height", type=int, default=96, help="固定输入高度 (96 或 320)")
    parser.add_argument("--width", type=int, default=128, help="固定输入宽度 (128 或 320)")
    parser.add_argument("--image", type=str, default=None, help="可选：真实测试图片路径")
    parser.add_argument("--atol", type=float, default=1e-4, help="原始输出最大绝对误差容限")
    args = parser.parse_args()

    cfg = get_config(args.network)
    audit_onnx_graph(args.onnx, args.height, args.width)
    compare_pytorch_and_onnx(
        cfg=cfg,
        weights_path=args.weights,
        onnx_path=args.onnx,
        height=args.height,
        width=args.width,
        image_path=args.image,
        atol=args.atol,
    )


if __name__ == "__main__":
    main()
```