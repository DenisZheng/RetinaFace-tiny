# RetinaFace-MV2-0.35：Docker 训练、导出与 B3-B 量化

**本页保留历史 MobileNetV2-0.35 B3-B 训练与量化流程；该模型已由 S3-Lite R1 取代为 CoreS3 主选。** 复现已上板的历史 B3-B 请按[三阶段训练与量化手册](b3b_reproduction.md)执行；本页提供旧流程所用的 Linux 训练环境和通用导出示例。当前 S3-Lite 主选、实板验收及 RV1126B 320×320 通用 ONNX 指引见 [S3-Lite 复现手册](s3_lite_reproduction.md) 与 [选型报告](../reports/s3_lite_selection_20261216.md)。重新训练需另行授权，使用独立容器和空输出目录。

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
├── retinaface-pytorch/          # 本次实验的源码快照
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
├── init/                        # 热启动权重（只读）
├── calib_128x96/                # 量化校准集，与业务帧隔离
├── test_120_business/            # 120 帧、194 个有效标注，仅作历史回归
└── espdl_out/                   # ESP-PPQ 量化输出的 .espdl 模型与误差报告
```

---

## 2. 构建与启动训练 Docker 容器

### 2.1 训练镜像

直接使用仓库根目录的 [Dockerfile.train](../Dockerfile.train)。基础镜像和依赖版本以该文件为准。源码、数据和权重通过挂载提供，ESP-PPQ 使用独立环境。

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
    -v ~/workspace/retinaface-esp32/init:/init:ro \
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

> **数据隔离**：120 张历史业务图与 WIDER val 有重合，不能作为独立验收集。训练容器不挂载业务回放目录。业务图不得进入训练或量化校准，不用于调整超参数。

---

## 4. 训练前自检

在训练容器核对模型结构、训练增强和部署尺度。真实数据冒烟要求见 [B2 检查表](retinaface_mv2_0_35_b2.md)。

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
# 1. 验证 320x320 经过 Augmentation 后的实际训练 Batch（确认小脸标注保留且 8px Anchor 有正样本）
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

### 5.1 按三阶段配方训练 B3-B

使用 [train_b3b.py](../scripts/train_b3b.py)，依次训练 B2（250 轮，从头开始）、B3-A（50 轮，QFL + HNM）和 B3-B（50 轮，QFL，关闭 HNM）。两次交接都用上阶段的最佳 EMA。历史最佳轮次分别为 250、38、7。只重训 B3-B 时，指定 **B3-A** 的归档最佳权重，脚本按 SHA-256 校验。

以下命令只预检。正式执行、断点恢复及归档权重启动见[复现手册第 2 节](b3b_reproduction.md)。

```bash
python scripts/train_b3b.py --stage b2 --data-root /data/datasets/widerface --runs /workspace/espdl_out/b3b-run-01
```

### 5.2 恢复和评估

- 使用 `train_b3b.py` 时，恢复同一阶段保留原参数并加 `--resume --execute`。入口会校验父权重和配方，传给 `train.py` 的只有 `--resume`，不重复加载初始权重。
- 内部 AP50 用 [evaluate_widerface.py](../evaluate_widerface.py) 的 `--val-data ./data/widerface/val`。官方 WIDER 评估另用 `--wider-txt --fixed-size 320 --no-upscale` 导出预测，再按官方协议评分。两次均指定相同的 `--network` 和 `--weights`，分别记录。
- 下节为两个尺寸的导出示例，先设置 `RUNS=/workspace/espdl_out/b3b-run-01`，确保输出文件尚不存在。只复现选定模型时，按[复现手册第 3 节](b3b_reproduction.md)导出 128×96 即可。

---

## 6. 静态 ONNX 导出与 9 路一致性校验

### 6.1 导出 `320x320` 与 `128x96` 两个固定尺寸 ONNX
在 `scripts/onnx_export.py` 中确认已传入 `export_espdl=True`、`opset_version=18`、`do_constant_folding=True`。仅在导出器支持时显式传 `dynamo=False`：

```bash
# 导出 320x320 固定尺寸 ONNX
python scripts/onnx_export.py \
    --network mobilenet_v2_0.35 \
    --weights "$RUNS/b3b/mobilenet_v2_0.35_best.pth" \
    --output "$RUNS/retinaface_mv2_035_320.onnx" \
    --height 320 \
    --width 320 \
    --opset 18

# 导出 128x96 (H=96, W=128) 固定尺寸 ONNX
python scripts/onnx_export.py \
    --network mobilenet_v2_0.35 \
    --weights "$RUNS/b3b/mobilenet_v2_0.35_best.pth" \
    --output "$RUNS/retinaface_mv2_035_128x96.onnx" \
    --height 96 \
    --width 128 \
    --opset 18
```

### 6.2 执行 9 路 ONNX 静态图体检与 PyTorch 对齐校验

```bash
# 校验 320x320 ONNX
python scripts/verify_onnx_9out.py \
    --network mobilenet_v2_0.35 \
    --weights "$RUNS/b3b/mobilenet_v2_0.35_best.pth" \
    --onnx "$RUNS/retinaface_mv2_035_320.onnx" \
    --height 320 \
    --width 320

# 校验 128x96 ONNX（建议附带一张真实验证图同步验证端到端解码坐标）
python scripts/verify_onnx_9out.py \
    --network mobilenet_v2_0.35 \
    --weights "$RUNS/b3b/mobilenet_v2_0.35_best.pth" \
    --onnx "$RUNS/retinaface_mv2_035_128x96.onnx" \
    --height 96 \
    --width 128 \
    --image ./data/widerface/val/images/0--Parade/0_Parade_Parade_0_364.jpg --atol 1e-5 --strict-nms
```

必须看到 `[ALL PASSED]` 后，才允许进入下一节 ESP-PPQ 量化。

---

## 7. ESP-PPQ 量化与复现

使用独立 CPU 环境和 [quantize_b3b.py](../scripts/quantize_b3b.py)，按[复现手册第 4 节](b3b_reproduction.md)运行。脚本依次校验 256 张原图、执行 MSE、复载原生图、运行 batch=8 TQT，生成 `reproduction.json`。默认模式逐阶段核对 SHA-256，最终必须看到 `identical_espdl=True`。

通用 [quantize_espdl.py](../scripts/quantize_espdl.py) 用于单项对照，不要用目录排序取图或单帧 `--tqt` 代替选定模型的量化流程。

## 8. 结果与 CoreS3 回放

| 核查内容 | 记录 |
|---|---|
| 训练内部最佳轮次、官方 WIDER、128×96 FP32 与主机量化对照 | [主机证据](../reports/w8a8_host_20261214.json) |
| CoreS3 检测曲线、五点识别与恢复证据 | [实板证据](../reports/w8a8_board_20261214.json) |
| B3-B 选型理由、单核耗时、文件大小与复核命令 | [完整报告](../reports/w8a8_20261214.md) |

历史回放使用 ESP-IDF 5.4.4 和 ESP-DL 3.3.13。双模型回放镜像不用于发布；再次上板前需核对当前留机状态并取得授权。当前 S3-Lite R1 的同尺寸官方模型 WIDER 对比见[机器可读报告](../reports/widerface_official_same_size_20261216.json)；该结果与本页历史 B3-B 配方分开，不应交叉套用。

---

## 9. 常见故障排查清单

| 故障现象 | 最可能原因 | 排查与解决 |
| :--- | :--- | :--- |
| Docker 训练报错 `Bus error (core dumped)` | 容器默认 `/dev/shm` 仅 64MB | 启动容器时务必加 `--shm-size=16g` 或减小 `--num-workers` |
| `check_anchors.py` 报告 `8~16px` 人脸数为 0 | 标注或增强后小脸被过滤 | 检查 `scale_min_face_size=False`，按 B2 记录复核小脸监督和裁剪 |
| `verify_onnx_9out.py` 报存在 `LeakyRelu` | `models/common.py` 仍实例化了 `LeakyReLU(0.0)` | 显式判断 `slope == 0.0` 时改用 `nn.ReLU(inplace=True)` |
| `verify_onnx_9out.py` 报存在 `Shape/Gather` | FPN 导出分支未切换到 `scale_factor=2` 或未传 `dynamo=False` | 确认 `export_espdl=True` 透传给 FPN 且导出加 `dynamo=False` |
| INT8 量化后精度骤降或全零输出 | 校准集误做了 RGB 转换或 `/255.0` 归一化 | 核对 `CalibDataset`：必须 BGR、减 `[104, 117, 123]`、不除 `255` |
| `128x96` 检出框全偏移或宽高颠倒 | `PriorBox` 误传 `(128, 96)` 或把 `min_sizes` 二次缩小 | 确认 `PriorBox(cfg, image_size=(96, 128))` 且沿用绝对像素 `min_sizes` |