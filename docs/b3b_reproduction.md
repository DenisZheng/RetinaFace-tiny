# CoreS3 B3-B：从训练到纯 W8A8 的复现手册

**要拿到已上板的同一份模型，从归档 ONNX 和 256 张原始 JPEG 开始，执行第 4 节。** 请长期保留原始 ONNX，仅保留 `.pth` 或 MSE 文件不足以复现这次 TQT。要重新训练，从第 1 节开始。B3-B 的起点是 **B3-A 第 38 轮的 EMA 最佳权重**，不能直接用 B2 或任意同名 `best.pth`。

| 目标 | 从哪里开始 | 怎么判断成功 |
|---|---|---|
| 重做历史量化 | 第 4 节，归档 `b3b_ema_128x96.onnx` | MSE 和最终 `.espdl` 都与归档 SHA-256 一致 |
| 从最佳权重重新导出 | 第 3 节，B3-B 第 7 轮 `best.pth` | 九路输出严格对拍；另核对 ONNX、最终 `.espdl` 各自的 SHA-256 |
| 重新训练 | 第 2 节，B2 从头开始，或指定已核验的历史父权重 | 各阶段按本轮内部 AP50 取最佳 EMA，比较权重哈希，重新评估新模型 |
| 本轮随机初始化对照 | 第 2.0 节，`b3b_scratch350` | QFL + 关闭 HNM 从第 1 轮启用，350 轮，比较内部 AP50 是否达到 36.1124% |

本手册的仓库根目录是 `RetinaFace-tiny/`。历史文件在仓库外，下面的 `../offline_54_retinaface_20261211/` 记作归档根目录。保留原始 JPEG、标注、三份最佳权重和原始 ONNX，仓库只保存代码、参数、清单和结果证据。已上板的模型及业务指标见[选型报告](../reports/w8a8_20261214.md)。

## 1. 固定代码、数据和训练条件

**不要仅凭分支名还原代码。** 2026-12-14 核查时 `main` 在 `315e256`，B2、B3-QFL、B4-ATSS 三个分支头均在 `8a51cc3`。历史 B2 来自干净的 `8a51cc3ff2185687846cf31c4123f3ff5dfd2749`。B3 的 QFL、关闭 HNM 和权重热启动依赖后续工作区改动。迁机要带上包含本手册的完整源码，尤其是 [train.py](../train.py)、[损失](../layers/modules/multibox_loss.py)、[匹配](../utils/box_utils.py)、[训练入口](../scripts/train_b3b.py)、量化脚本、变量顺序表及校准清单。B4 的 ATSS、B3-C 的 DIoU 都不参与 B3-B。

在独立 Linux 训练容器内按 [Docker 流程第 1 至 4 节](retinaface_mv2_0_35_docker.md) 准备环境和数据，使用 [Dockerfile.train](../Dockerfile.train)：PyTorch 2.4.1、CUDA 12.1、cuDNN 9、NumPy 1.26.4、OpenCV 4.10.0.84、ONNX 1.16.2、ORT 1.19.2。不要用上游 `requirements.txt` 覆盖它。原始 ONNX 记录的导出器为 PyTorch 2.4.1。容器配方与原机完整软件清单分开看，第 5 节列出核验范围。

数据根目录下分别需要 `train/{label.txt,images/}`、`val/{label.txt,images/}`。归档的 `widerface_labels/` 只有标注，足够做配方预检，不够训练。使用对应的 WIDER 原图和原标注顺序，不重排、不转码。

| 标注 | 图像条目 | `label.txt` SHA-256 |
|---|---:|---|
| train | 12,880 | `9845b2a68e42dc015de6045d752f5337419c82c890fc92500e9e6390081515e6` |
| val | 3,226 | `4d42a89243b0f03135dcfbded8a1f81022ab919377b1a88011d6bdce13077c00` |

共同参数：`mobilenet_v2_0.35`，320×320，种子 42，batch=32，workers=8，`drop_last=True`，每轮 402 批。SGD/Nesterov，momentum=0.9，weight decay=0.0005（BN、bias 不衰减），按批线性预热、衰减，AMP，梯度裁剪 10，EMA `decay=0.9999, tau=2000`。固定 IoU 匹配，门槛 0.35，保留 [B2 小脸、Ignore 和几何修复](retinaface_mv2_0_35_b2.md)，框用 Smooth L1，不修改 [config.py](../config.py) 中的 Anchor 和裁剪尺度。

| 阶段 | 初值 | 总轮数 | 分类 / 难负样本挖掘 | 峰值 → 最低学习率 | 预热 | 历史最佳轮 / 内部 AP50 |
|---|---|---:|---|---|---:|---|
| B2 | 随机初始化，`pretrain=False` | 250 | CE / 7:1 | 0.01 → 0.0001 | 5 | 250 / 35.5237% |
| B3-A | B2 最佳 EMA | 50 | QFL β=2 / 7:1 | 0.0005 → 0.00001 | 1 | 38 / 36.0542% |
| B3-B（历史流程） | B3-A 最佳 EMA | 50 | QFL β=2 / 关闭 | 0.0005 → 0.00001 | 1 | 7 / 36.1124% |
| 本轮随机初始化对照 | 随机初始化，`pretrain=False` | 350 | QFL β=2 / 从第 1 轮关闭 | 0.0005 → 0.00001 | 1 | 待实测，基准 36.1124% |

**不要把两个 50 轮改成 38 和 7。** 这会从第一轮起改变学习率曲线。跨阶段只加载最佳权重，新建优化器、调度器、AMP 和 EMA；不传上一阶段的 checkpoint。`last.pth`、`final.pth` 均不用于交接。

## 2.0 随机初始化、固定 B3-B 配方训练 350 轮（新实验）

该对照从随机初始化开始，QFL（β=2）和关闭 HNM 从第 1 轮启用，保持 B3-B 的学习率、匹配、框损失和其他训练参数，只将训练总长设为 350 轮。它测试“同一套 B3-B 参数从零训练能否达到基准”，**不是原始 B3-B 的历史重训**。现有证据不能预判结果。运行前按本次授权确认训练机、数据、GPU、显存和磁盘均满足要求。

```bash
DATA=/data/datasets/widerface
RUNS=/workspace/espdl_out/b3b-scratch350-20261214
python scripts/train_b3b.py --stage b3b_scratch350 --data-root "$DATA" --runs "$RUNS" --execute \\
    2>&1 | tee "$RUNS.log"
```

训练器会使用 `pretrain=False`，建立独立的随机初始化模型和输出目录，训练 350 轮，以内部 AP50 选出 `best.pth`；`completed.json` 记录最佳 AP50、模型 SHA-256 以及是否达到 36.1124% 基准。中断恢复需保留同一输出目录和日志，继续执行原命令并加 `--resume`。不要把该结果覆写到 B2/B3-A/B3-B 的历史目录。

**2026-12-15 结果：** GTX 1060 上 350/350 轮及 350 次内部验证均完成。最佳 AP50 为 **27.5696%（第 341 轮）**，第 350 轮为 27.5493%，未达到 B3-B 的 36.1124% 基准，差 8.5428 个百分点。最佳 EMA `mobilenet_v2_0.35_best.pth` SHA-256 为 `3582fb0fd6b742d6ed6fd0b9dacd6426aaacaab6a76f4a8751b8016421fba5b5`。训练函数已正常写出 best、last、final 和 checkpoint。外层收尾在写 `completed.json` 前遇到 `NameError: best_sha is not defined`，使容器退出码为 1；已修复该收尾错误并加入回归测试。此 AP50 是训练内部验证集成绩，不是独立产品验收。

本次运行目录：`/home/asc/workspace/retinaface-esp32/runs/b3b-scratch350-20261214-72f3cbc/`。

## 2.1 按历史谱系分阶段训练

以下为容器内 Bash。先核对 GPU、空闲磁盘、源码、镜像、挂载和输出目录。原始谱系中每段是一个独立进程。`--runs` 使用本次专属路径，三个阶段共用，后续运行换新路径。

```bash
set -euo pipefail
DATA=/data/datasets/widerface
RUNS=/workspace/espdl_out/b3b-run-01
python scripts/train_b3b.py --stage b2 --data-root "$DATA" --runs "$RUNS"
```

预检输出 `B3B_RECIPE` 和实际传给 `train.py` 的参数，不创建目录、不启动训练。确认后执行：

```bash
mkdir "$RUNS"
for stage in b2 b3a b3b; do
    python -u scripts/train_b3b.py --stage "$stage" --data-root "$DATA" --runs "$RUNS" --execute \
        2>&1 | tee "$RUNS/$stage.log"
done
```

- 新实验会在工作目录生成 `recipe.json`（配方、源码与标注哈希、PyTorch/CUDA 版本）和 `completed.json`（最佳权重哈希、最佳内部 AP50、与 B3-B 36.1124% 基准的比较）。历史谱系各阶段则记录其父权重 SHA。
- 同阶段中断恢复：保留原 `--stage`、`--data-root`、`--runs`、原有的 `--archived-parent` 参数，加 `--resume --execute`。入口核对原始配方，再让 `train.py` 恢复本阶段 checkpoint，不再传 `--init-weights`。换新日志名，保留中断时的日志。
- **仅重训 B3-B**：将归档根目录的 `b3a/mobilenet_v2_0.35_best.pth` 按下例只读挂到 `/init/b3a/`。要从 B3-A 开始，改为 `--stage b3a`，父目录改为 `/init/b2/`，之后正常运行 B3-B。预检通过后，获准再加 `--execute`。

```bash
python scripts/train_b3b.py --stage b3b --data-root "$DATA" --runs /workspace/espdl_out/b3b-only-01 \
    --archived-parent /init/b3a/mobilenet_v2_0.35_best.pth
```

历史三份权重同名，文件名为 `mobilenet_v2_0.35_best.pth`。`--archived-parent` 只接受父阶段对应的历史哈希：

| 归档子目录 | 71 层 BN 的批次计数 | 最佳 EMA 权重 SHA-256 |
|---|---:|---|
| `b2/` | 100,500 | `24f5ca556f2abcbf1eefe1a0cf9f52aa4db6855c76413a8ba137cb4eed7f4e49` |
| `b3a/` | 115,776 | `8e8cc7772ee80f33f570217aaf342cafa8375347febaae26d8138bbb1d84f958` |
| `b3b/` | 118,590 | `402683fced218d77cf58cc7ba7a5aec9cb7ecbda55fe35b9f5f9027053e09156` |

原日志 `b3a/train-b3a-50.log` 和 `b3b/train-b3b-50.log` 都只写了 `/init/mobilenet_v2_0.35_best.pth`。结合各轮内部 AP50 和 71 层 BN 的整数计数可还原交接轮次：`115776 − 38×402 = 100500`，`118590 − 7×402 = 115776`。这支持上述父子关系；表中 SHA 来自现存归档，历史日志没有记录当时挂载文件的 SHA。

## 3. 从 B3-B 最佳权重导出和对拍

仍在训练容器的仓库根目录。以下使用第 2 节新训练的 `best.pth`。重导历史权重时改用 `/init/b3b/mobilenet_v2_0.35_best.pth`，把 `EXPORT` 指到另一个新目录。320×320 用于训练和官方评估，量化只接受 128×96。

```bash
set -euo pipefail
PTH="$RUNS/b3b/mobilenet_v2_0.35_best.pth"
EXPORT="$RUNS/export"
mkdir "$EXPORT"
ONNX="$EXPORT/b3b_ema_128x96.onnx"
python scripts/onnx_export.py --network mobilenet_v2_0.35 --weights "$PTH" \
    --output "$ONNX" --height 96 --width 128 --opset 18
python scripts/verify_onnx_9out.py --weights "$PTH" --onnx "$ONNX" --height 96 --width 128 \
    --image "$DATA/val/images/0--Parade/0_Parade_Parade_0_364.jpg" --atol 1e-5 --strict-nms
sha256sum "$PTH" "$ONNX"
```

必须看到 `[ALL PASSED]` 和 `identical NMS choices`。静态图输入 `[1,3,96,128]`，按步长 8、16、32 各输出分类、框、五点。随机输入和真实图片均按 `rtol=0, atol=1e-5` 对拍；解码像素误差另计。通过数值对拍不等于文件相同。原始 ONNX SHA-256 为 `1bd3bc4b44077334897d96d7ba1f45a7101aa8788dcbae585c48d71c773f856c`。

## 4. 从 ONNX 复现 MSE-256 和 batch=8 TQT

在 Windows 的仓库根目录运行 PowerShell。使用独立的 Python 3.10.7 CPU 环境。已有环境可直接指定 `$Q`；下列安装命令用于新环境，依赖版本见 [requirements-esp-ppq.txt](../requirements-esp-ppq.txt)。

```powershell
py -3.10 -m venv .venv-b3b-ppq
$Q = '.venv-b3b-ppq/Scripts/python.exe'
& $Q -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
if ($LASTEXITCODE) { throw '安装 CPU PyTorch 失败' }
& $Q -m pip install -r requirements-esp-ppq.txt
if ($LASTEXITCODE) { throw '安装量化依赖失败' }
```

默认严格模式只需要原始 ONNX、WIDER val 中清单指定的 JPEG 和本仓库。下面按现有本机布局举例，迁机只需修改输入位置。输出目录必须不存在。

```powershell
$Onnx = '../offline_54_retinaface_20261211/b3b/b3b_ema_128x96.onnx'
$Images = '../../espressif/espdl_poc/WIDER_val_for_scrfd/images'
$Out = '../b3b-quant-01'
& $Q scripts/quantize_b3b.py --onnx $Onnx --images $Images --out-dir $Out
if ($LASTEXITCODE) { throw 'B3-B 量化或哈希核对失败，保留现场' }
Get-FileHash "$Out/model.espdl" -Algorithm SHA256
```

**新训练或不同版本重新导出的图**：先通过第 3 节，再显式传 `--retrained`，用新目录运行。该选项允许输入和产物哈希与归档不同，仍强制图结构、校准集和位宽审计。以 `reproduction.json` 中的 `identical_espdl` 判断最终文件是否相同，不以进程退出码判同。

1. [量化入口](../scripts/quantize_b3b.py) 只在副本上执行 ONNX 简化。按[校准清单](../reports/b2_business_20261207/calibration.json)的 `items` 原序逐一读取 256 张 JPEG，校验文件和预处理张量 SHA。旧 `used`、`calibration_steps=32` 属于 KL 对照。居中补边到 320×240，模拟 RGB565LE 和板端定点缩放，转 BGR、减 `[104,117,123]`，不除 255。张量包 SHA-256 为 `89b68f19f6a579ed3f3dc7bfc439c869aae0124f7d51584958f889be014a9a0c`。
2. ESP-PPQ 1.3.11，CPU 两线程，种子 20261211。MSE 校准 batch=1、256 步，关闭 Equalization。按各输入连接恢复 70 个 `Clip`/`Resize` 常量名，再按[归档顺序](../scripts/b3b_variable_order.json)排列 377 个变量，消除 Python 集合遍历顺序对文件的影响。顺序表不含权重。
3. 从本次生成的 `baseline.native` 重新加载，重置种子，按同一顺序 batch=8、32 批做 TQT。43 块，每块 500 步，`lr=1e-5`、`block_size=4`，更新被动参数再导出。通用 `quantize_espdl.py --tqt` 的单帧配置不能替代此过程。
4. 全部 145 个算子使用 `ESPDL_S3_INT8`，检查 536 项量化配置、80 个平台规定的 20 位 bias、15 处 Add/Concat 刻度对齐。权重与激活均为 8 位。检查 `reproduction.json` 中的输入指数（历史为 +1）、九路输出刻度和下表。`.native` 是中间文件，不按其序列化字节判定设备模型。

| 产物 | 已选版本 SHA-256 |
|---|---|
| `baseline.espdl` | `7da4f1ebfb368ef27af8aaa1929ab26f9229e869f5440b870f1a2ef1f76ea8d5` |
| `model.espdl`，449,232 字节 | `592f2cd7fdade9efbbddb931d054489efbfe020c22c04cdf83b2896d4fb6ac4f` |

## 5. 已复现到哪一步

- **量化已按字节复现。** 2026-12-14 从归档原始 ONNX 和原始 JPEG 运行第 4 节，生成独立的 MSE 和 TQT 文件。两份与各自原件逐字节比较均为 0 处差异，终端输出 `B3B_TQT_DONE ... identical_espdl=True`。本机记录：`../b3b_repro_20261214/replay/reproduction.json`。验证使用现有环境，未从空环境联网安装。
- **导出按数值和文件分别核对。** 用同一 B3-B 最佳权重在本机 PyTorch 2.5.1+cpu、ONNX 1.17.0 重导，215 个节点相同，160 个参数张量中 115 个有差异，最大绝对差 `9.54e-7`。原图和重导图均通过第 3 节严格对拍。重导图 SHA-256 `1da895898c90f8f3dbbeb80f37597db2ac36383903ea4a1d492be785b4d748f4`，不能替换原图归档。
- **重导图的量化对照。** 用 `--retrained` 跑完同样的 43 块。MSE 的 `.espdl` 与原件相同，但 TQT 读取的 `baseline.native` 保留了上述 115 个浮点参数张量差异。第一块优化后的损失已不同（原图 0.6220，重导图 0.6206）。最终文件同为 449,232 字节，其中 24,286 字节不同，SHA-256 `6618023f1432aef5ddf6d08f726a1555775212b63ea1ef568a604363a0e21f11`，不作选定模型。对照记录：`../b3b_repro_20261214/from_pth/reproduction.json`。尚未在原机环境重新导出，不能只凭版本差异认定原因。
- **训练已核对配方和历史结果。** 三阶段预检通过。本地合成数据 CPU 测试每阶段只跑 1 轮、3 批，保持原学习率总轮数，batch=2、workers=0。三次 `best.pth` 都与当轮 EMA 逐张量一致，BN 计数依次为 3、6、9，学习率调度和 EMA 更新计数每段都从头走到 3。未重新执行 350 轮 GPU 训练。原训练机 SSH 超时，B3 启动脚本、全部环境版本和挂载内容未重新核实。B3 的 workers、优化器细项按 B2 启动脚本和仓库实现固定；没有历史 GPU 重训逐字节一致的证据。

新权重需分别记录内部验证、官方 WIDER、128×96 FP32、主机 W8A8 和实板结果。历史 120 帧与 WIDER val 有重合，只作回归评分，不参与训练、校准、TQT 或调参。与已选文件不同的产物不得沿用原实板成绩。再次刷机前单独核对设备并取得授权。
