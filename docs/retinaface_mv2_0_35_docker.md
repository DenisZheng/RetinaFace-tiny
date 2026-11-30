# RetinaFace-MV2-0.35 Docker 训练、导出与 ESP-PPQ 量化全流程

本文档用于指导基于 Fork 后的 `retinaface-pytorch` 仓库（**直接在 `main` 分支开发**），在 Docker 环境中完成 **数据准备 → Anchor 校验 → `320x320` 训练 → `320x320` / `128x96` 9 路 ONNX 导出与一致性校验 → ESP-PPQ INT8 量化 → CoreS3 真机验收** 的端到端复现流程。

---

## 1. 环境前提与宿主机目录规划

### 1.1 软硬件前提
- 宿主机配备 NVIDIA GPU（建议显存 $\ge 8\text{ GB}$），已安装 NVIDIA 驱动与 `nvidia-container-toolkit`。
- 已安装 Docker（`docker --version` 正常，且 `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi` 可见显卡）。
- 量化阶段单独使用 ESP-PPQ 专用环境（避免与训练环境 PyTorch / ONNX 版本冲突）。

### 1.2 推荐宿主机目录结构
将代码、数据、权重和业务测试集物理隔离，挂载进入容器后所有训练产物自动落盘到宿主机：

```text
~/workspace/retinaface-esp32/
├── retinaface-pytorch/          # Fork 后的仓库（直接在 main 分支开发）
│   ├── config.py
│   ├── train.py
│   ├── models/
│   ├── utils/
│   ├── scripts/
│   │   ├── onnx_export.py
│   │   ├── check_anchors.py     # Anchor 正样本覆盖率验证脚本
│   │   └── verify_onnx_9out.py  # 9 路 ONNX 体检与一致性验证脚本
│   └── weights/                 # 训练 checkpoint、best.pth、ONNX 产物
├── datasets/
│   └── widerface/               # 标准 WIDER FACE 训练集与验证集
│       ├── train/
│       │   ├── images/
│       │   └── label.txt
│       └── val/
│           ├── images/
│           └── label.txt
├── calib_128x96/                # ESP-PPQ 独立量化校准集（严禁包含 120 张业务测试图）
├── test_120_business/           # 最终验收用 120 张业务图与 194 个标注（训练全程禁止接触）
└── espdl_out/                   # ESP-PPQ 量化输出的 .espdl 模型与误差报告
```

---

## 2. 构建与启动训练 Docker 容器

### 2.1 编写训练镜像 `Dockerfile.train`
在仓库根目录（`main` 分支）新增 `Dockerfile.train`，固定 PyTorch + OpenCV + ONNX/ONNXRuntime + MACs 统计工具版本：

```dockerfile
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    tmux \
    vim \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir \
    opencv-python-headless==4.10.0.84 \
    numpy==1.26.4 \
    scipy \
    tqdm \
    onnx==1.16.2 \
    onnxruntime==1.19.2 \
    onnxsim \
    thop \
    tensorboard

WORKDIR /workspace/retinaface-pytorch
```

### 2.2 构建镜像并启动交互式容器

```bash
cd ~/workspace/retinaface-esp32/retinaface-pytorch

# 1. 构建训练镜像
docker build -t retinaface-esp32-train:cu121 -f Dockerfile.train .

# 2. 启动容器（重点：--shm-size=16g 防止多进程 DataLoader 爆共享内存）
docker run -it --gpus all \
    --name retinaface_mv2_035_train \
    --shm-size=16g \
    -v ~/workspace/retinaface-esp32/retinaface-pytorch:/workspace/retinaface-pytorch \
    -v ~/workspace/retinaface-esp32/datasets:/data/datasets:ro \
    -v ~/workspace/retinaface-esp32/test_120_business:/data/test_120_business:ro \
    -v ~/workspace/retinaface-esp32/espdl_out:/workspace/espdl_out \
    retinaface-esp32-train:cu121 /bin/bash
```

进入容器后，先在仓库目录内创建数据集软链（保持上游默认路径习惯）：

```bash
mkdir -p ./data
ln -sfn /data/datasets/widerface ./data/widerface
```

---

## 3. 数据集准备与标注校验

### 3.1 `label.txt` 格式核对
上游 `utils/dataset.py` 读取 WIDER FACE 5 关键点标注格式：
- 每张图以 `# <相对路径>` 开头（例如 `# 0--Parade/0_Parade_marchingband_1_849.jpg`）；
- 随后每行对应一张人脸，包含 **19 个核心字段**（加末尾 `blur` 共 **20 个字段**）：
  `x y w h  lm1_x lm1_y lm1_v  lm2_x lm2_y lm2_v  lm3_x lm3_y lm3_v  lm4_x lm4_y lm4_v  lm5_x lm5_y lm5_v  [blur]`
- 无关键点标注的人脸须将关键点坐标写为 `-1.0`（保证 `label[4] < 0`，与上游 `MultiBoxLoss` 的 landmark 掩码逻辑一致）。

### 3.2 复用 SCRFD-tiny 标注的转换校验（如需要）
如果直接复用现有 SCRFD-tiny 训练集标注，请通过独立脚本转换为上述 `label.txt`（不修改原文件），并在容器内执行以下 4 项快速核对：

```bash
# 1. 统计图片总数（以 # 开头的行）
grep -c '^#' ./data/widerface/train/label.txt

# 2. 统计人脸总数（非 # 开头的有效行）
grep -vc '^#' ./data/widerface/train/label.txt

# 3. 抽查前 10 行字段数量（应为 19 或 20）
awk '!/^#/ {print NF}' ./data/widerface/train/label.txt | head -n 10

# 4. 确认无关键点人脸标记符合 < 0 约定
awk '!/^#/ && $5 < 0 {c++} END {print "无关键点人脸数:", c+0}' ./data/widerface/train/label.txt
```

> **数据隔离铁律**：在任何情况下，`/data/test_120_business` 中的 120 张业务测试图均不得进入 `train/label.txt`、`val/label.txt` 或量化校准集。

---

## 4. 训练前必做自检（`main` 分支）

在启动 250 Epoch 正式训练前，必须在容器内完成以下 3 项检查，避免白跑算力：

### 4.1 检查 Backbone 截断、激活函数与 MACs

```bash
python - <<'EOF'
import torch
from thop import profile
from config import get_config
from models import RetinaFace

cfg = get_config("mobilenet_v2_0.35")
model = RetinaFace(cfg=cfg, export_espdl=True).eval()

# 检查是否存在 LeakyReLU 或 1280 通道层
for name, m in model.named_modules():
    assert not isinstance(m, torch.nn.LeakyReLU), f"发现残留 LeakyReLU: {name}"
    if isinstance(m, torch.nn.Conv2d):
        assert m.out_channels != 1280 and m.in_channels != 1280, f"发现 1280 通道层未截断: {name}"

for h, w in [(320, 320), (96, 128)]:
    dummy = torch.randn(1, 3, h, w)
    macs, params = profile(model, inputs=(dummy,), verbose=False)
    print(f"Input ({h}x{w}) -> Params: {params/1e3:.2f} K | MACs: {macs/1e6:.2f} M")
EOF
```

预期结果：
- 无 `LeakyReLU` 报错，无 `1280` 通道残留报错；
- 参数量约 `303K`，`128x96` MACs 约 `17.3M`。

### 4.2 运行 Anchor 覆盖率检查（训练增强后 & `128x96` 部署）

```bash
# 1. 验证 320x320 经过 Augmentation 后的实际训练 Batch（重点确认 8px 阈值已生效）
python scripts/check_anchors.py \
    --network mobilenet_v2_0.35 \
    --mode train_aug \
    --data-path ./data/widerface/train/label.txt \
    --num-batches 50 \
    --batch-size 32

# 2. 验证 128x96 (H=96, W=128) 部署尺度的 Anchor 覆盖率
python scripts/check_anchors.py \
    --network mobilenet_v2_0.35 \
    --mode deploy_128x96 \
    --data-path ./data/widerface/val/label.txt \
    --resize-mode stretch \
    --max-images 1000
```

**放行标准**：
- `train_aug` 报告中 `[8, 16) px` 区间人脸数明显大于 0，且 `Anchor 8px` 有充足正样本（不触发 `CRITICAL WARNING`）；
- `deploy_128x96` 特征图严格为 `12x16`、`6x8`、`3x4`，总 Anchor 数为 `504`；
- BBox 编解码闭环最大绝对误差 $\le 10^{-5}$。

---

## 5. `320x320` 模型训练流程

建议在容器内开启 `tmux` 会话运行训练，避免 SSH 断连中断进程：

```bash
tmux new -s train_mv2_035
```

### 5.1 基线监督训练（实验B首轮，沿用上游默认学习率）

```bash
mkdir -p ./weights/mv2_035_baseline ./logs

python train.py \
    --network mobilenet_v2_0.35 \
    --train-data ./data/widerface/train \
    --save-dir ./weights/mv2_035_baseline \
    --batch-size 32 \
    --num-workers 8 \
    2>&1 | tee ./logs/train_mv2_035_baseline.log
```

### 5.2 断点续训
若训练意外中断，利用上游自带的 checkpoint 恢复机制继续训练（根据你修改后的 `train.py` 参数确认 `--resume` 开关）：

```bash
python train.py \
    --network mobilenet_v2_0.35 \
    --train-data ./data/widerface/train \
    --save-dir ./weights/mv2_035_baseline \
    --batch-size 32 \
    --resume \
    2>&1 | tee -a ./logs/train_mv2_035_baseline.log
```

### 5.3 前期收敛监控与 `pretrain=False` 学习率兜底对照
因为实验B采用 `pretrain=False` 从头训练窄通道 `DWConv` 网络，前 30~50 Epoch 重点观察：
1. `loss_loc`、`loss_conf`、`loss_land` 是否稳定下降；
2. 独立验证集（WIDER FACE Val）的 AP50 增长斜率。

**兜底触发条件**：若 50 Epoch 后 Loss 下降明显偏缓，或 100 Epoch 验证集 AP50 远低于预期，在保持优化器（SGD）、Loss 和网络结构完全不变的前提下，另开独立输出目录执行一组 **`lr=1e-2` + 5 Epoch 线性 Warmup** 对照实验：

```bash
mkdir -p ./weights/mv2_035_lr1e2

python train.py \
    --network mobilenet_v2_0.35 \
    --train-data ./data/widerface/train \
    --save-dir ./weights/mv2_035_lr1e2 \
    --batch-size 32 \
    --learning-rate 1e-2 \
    --warmup-epochs 5 \
    --num-workers 8 \
    2>&1 | tee ./logs/train_mv2_035_lr1e2.log
```

### 5.4 独立验证集挑选最佳权重
使用独立验证集（非 120 张业务测试集）完成评估，确定 `best.pth` 与默认置信度阈值：

```bash
python evaluate_widerface.py \
    --network mobilenet_v2_0.35 \
    --weights ./weights/mv2_035_baseline/mobilenet_v2_0.35_best.pth
```

---

## 6. 静态 ONNX 导出与 9 路一致性校验

### 6.1 导出 `320x320` 与 `128x96` 两个固定尺寸 ONNX
在 `scripts/onnx_export.py` 中确认已传入 `export_espdl=True`、`opset_version=18`、`do_constant_folding=True`、`dynamo=False`：

```bash
# 导出 320x320 固定尺寸 ONNX
python scripts/onnx_export.py \
    --network mobilenet_v2_0.35 \
    --weights ./weights/mv2_035_baseline/mobilenet_v2_0.35_best.pth \
    --output ./weights/retinaface_mv2_035_320.onnx \
    --height 320 \
    --width 320 \
    --opset 18

# 导出 128x96 (H=96, W=128) 固定尺寸 ONNX
python scripts/onnx_export.py \
    --network mobilenet_v2_0.35 \
    --weights ./weights/mv2_035_baseline/mobilenet_v2_0.35_best.pth \
    --output ./weights/retinaface_mv2_035_128x96.onnx \
    --height 96 \
    --width 128 \
    --opset 18
```

### 6.2 执行 9 路 ONNX 静态图体检与 PyTorch 对齐校验

```bash
# 校验 320x320 ONNX
python scripts/verify_onnx_9out.py \
    --network mobilenet_v2_0.35 \
    --weights ./weights/mv2_035_baseline/mobilenet_v2_0.35_best.pth \
    --onnx ./weights/retinaface_mv2_035_320.onnx \
    --height 320 \
    --width 320

# 校验 128x96 ONNX（建议附带一张真实验证图同步验证端到端解码坐标）
python scripts/verify_onnx_9out.py \
    --network mobilenet_v2_0.35 \
    --weights ./weights/mv2_035_baseline/mobilenet_v2_0.35_best.pth \
    --onnx ./weights/retinaface_mv2_035_128x96.onnx \
    --height 96 \
    --width 128 \
    --image ./data/widerface/val/images/0--Parade/0_Parade_marchingband_1_20.jpg
```

必须看到 `[ALL PASSED]` 后，才允许进入下一节 ESP-PPQ 量化。

---

## 7. ESP-PPQ INT8 量化流程（目标：ESP32-S3 / ESP-DL 3.3.14）

### 7.1 启动 ESP-PPQ 量化容器
建议使用独立的 ESP-PPQ 容器（或宿主机专用 Conda/Venv）挂载导出的 ONNX、校准集与输出目录：

```bash
docker run -it --gpus all \
    --name esp_ppq_quant \
    -v ~/workspace/retinaface-esp32/retinaface-pytorch/weights:/workspace/onnx:ro \
    -v ~/workspace/retinaface-esp32/calib_128x96:/workspace/calib:ro \
    -v ~/workspace/retinaface-esp32/espdl_out:/workspace/espdl_out \
    <你的_esp_ppq_镜像名> /bin/bash
```

### 7.2 分步量化消融脚本模板（`quantize_espdl.py`）
严格遵循 **KL 基线 → Layerwise Equalization → TQT（若支持）→ 逐层误差分析 → 必要时局部 INT16** 的顺序执行：

```python
import glob
import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from esp_ppq.api import espdl_quantize_onnx, get_target_platform
from esp_ppq.quantization.analyse.layerwise import layerwise_error_analyse
from esp_ppq.api.setting import QuantizationSettingFactory


class CalibDataset(Dataset):
    """预处理必须与训练及 CoreS3 100% 一致：BGR、减 [104, 117, 123]、不除 255"""
    def __init__(self, img_dir: str, width: int = 128, height: int = 96, max_imgs: int = 256):
        self.paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))[:max_imgs]
        self.width = width
        self.height = height
        self.mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        img -= self.mean
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        return torch.from_numpy(img)


def run_quantization(
    onnx_path: str,
    calib_dir: str,
    espdl_out: str,
    use_equalization: bool = False,
    int16_ops: list = None,
):
    dataset = CalibDataset(calib_dir, width=128, height=96, max_imgs=256)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

    setting = QuantizationSettingFactory.espdl_setting()
    setting.equalization = use_equalization

    # 仅在逐层误差分析确认必要时，针对最敏感的局部算子开启 INT16
    if int16_ops:
        int16_platform = get_target_platform("esp32s3", num_of_bits=16)
        for op_name in int16_ops:
            setting.dispatching_table.append(operation=op_name, platform=int16_platform)

    quant_ppq_graph = espdl_quantize_onnx(
        onnx_import_file=onnx_path,
        espdl_export_file=espdl_out,
        calib_dataloader=dataloader,
        calib_steps=min(32, len(dataloader)),
        input_shape=[1, 3, 96, 128],
        target="esp32s3",
        num_of_bits=8,
        setting=setting,
        device="cuda" if torch.cuda.is_available() else "cpu",
        error_report=True,
        skip_export=False,
        export_test_values=True,
        verbose=1,
    )

    # 输出逐层 SNR 误差报告，定位分类/BBox/Landmark Head 敏感层
    reports = layerwise_error_analyse(
        graph=quant_ppq_graph,
        running_device="cuda" if torch.cuda.is_available() else "cpu",
        dataloader=dataloader,
        collate_fn=lambda x: x.to("cuda" if torch.cuda.is_available() else "cpu"),
    )
    return reports


if __name__ == "__main__":
    # 阶段 1：默认 KL 量化基线
    run_quantization(
        onnx_path="/workspace/onnx/retinaface_mv2_035_128x96.onnx",
        calib_dir="/workspace/calib",
        espdl_out="/workspace/espdl_out/mv2_035_128x96_kl_base.espdl",
        use_equalization=False,
    )
    # 阶段 2：开启 Layerwise Equalization
    run_quantization(
        onnx_path="/workspace/onnx/retinaface_mv2_035_128x96.onnx",
        calib_dir="/workspace/calib",
        espdl_out="/workspace/espdl_out/mv2_035_128x96_kl_eq.espdl",
        use_equalization=True,
    )
```

---

## 8. 5 阶段评估与 CoreS3 真机验收记录表

按顺序填齐下表，确认满足实验B第一目标（命中 $\ge 86/194$、AP50 $\ge 72.09\%$，最多 2 次误检）及五点关键点驱动 **MFN128D** 对齐识别验收：

| 评估阶段 | 输入尺寸 | 精度 | 命中数 (/194) | AP50 | 误检数 ($\le 2$) | MFN128D 对齐识别状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. WIDER FACE 独立验证集 | `320x320` | FP32 | - | _待填_ | - | - |
| 2. PC 120 张业务测试 | `320x320` | FP32 | _待填_ | _待填_ | _待填_ | - |
| 3. PC 120 张业务测试 | `128x96` | FP32 | _待填_ | _待填_ | _待填_ | - |
| 4. ESP-PPQ 量化仿真业务测试 | `128x96` | INT8 | _待填_ | _待填_ | _待填_ | - |
| 5. CoreS3 真机实测 | `128x96` | INT8 | _待填_ | _待填_ | _待填_ | _待填_ |

### CoreS3 真机资源 Profile 记录项
- 参数量 / 权重大小 / ONNX 大小 / `.espdl` 文件大小
- `320x320` MACs / `128x96` MACs
- CoreS3 实测单帧推理耗时（ms）
- 峰值 SRAM（KB）/ PSRAM 占用（KB）/ Flash 占用（KB）
- **专项定位**：SSH 三分支（尤其是 Stride 8 `12x16`）占总推理耗时与峰值 SRAM 的比例

---

## 9. 常见故障排查清单

| 故障现象 | 最可能原因 | 排查与解决 |
| :--- | :--- | :--- |
| Docker 训练报错 `Bus error (core dumped)` | 容器默认 `/dev/shm` 仅 64MB | 启动容器时务必加 `--shm-size=16g` 或减小 `--num-workers` |
| `check_anchors.py` 报告 `8~16px` 人脸数为 0 | `utils/transform.py` 仍残留 `16px` 过滤阈值 | 按方案第 6.1 节改为 `round(16 * img_dim / 640)` |
| `verify_onnx_9out.py` 报存在 `LeakyRelu` | `models/common.py` 仍实例化了 `LeakyReLU(0.0)` | 显式判断 `slope == 0.0` 时改用 `nn.ReLU(inplace=True)` |
| `verify_onnx_9out.py` 报存在 `Shape/Gather` | FPN 导出分支未切换到 `scale_factor=2` 或未传 `dynamo=False` | 确认 `export_espdl=True` 透传给 FPN 且导出加 `dynamo=False` |
| INT8 量化后精度骤降或全零输出 | 校准集误做了 RGB 转换或 `/255.0` 归一化 | 核对 `CalibDataset`：必须 BGR、减 `[104, 117, 123]`、不除 `255` |
| `128x96` 检出框全偏移或宽高颠倒 | `PriorBox` 误传 `(128, 96)` 或把 `min_sizes` 二次缩小 | 确认 `PriorBox(cfg, image_size=(96, 128))` 且沿用绝对像素 `min_sizes` |