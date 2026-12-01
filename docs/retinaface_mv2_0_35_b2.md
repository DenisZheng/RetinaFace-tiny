# RetinaFace-MV2-0.35 B2：Review 与开训检查

B2 在独立分支 `exp/retinaface-mv2-035-b2`。原实验 B 代码基线 `315e256`、250 轮产物和第 215 轮最佳权重保持不动。**先 Review；用户明确同意且下列真实数据和 GPU 检查通过后，才允许开始正式训练。** 本地合成数据检查不能代替远端放行。

## 这次改变了什么

- 保留 MV2-0.35、FPN/SSH 32 通道、检测头、五点、`320×320` 输入及原 Anchor。关闭短边 8 px 标注过滤，保留原裁剪尺度，另加 `1.1/1.3/1.5` 超界裁剪；颜色增强只处理真实像素，之后补 BGR 均值，框和五点仍使用同一裁剪坐标。
- 正常 IoU 门槛仍为 `0.35`；强制匹配只用 IoU `≥0.2` 的边。优先保留高 IoU 的贪心匹配，有遗漏才沿增广路径换位，在该阈值下最大化获配 GT 数量，不以最大化 IoU 总和为目标。对无正样本 GT，只有覆盖其面积至少 50%、且 Anchor 面积不超过 `max(GT 面积 × 16, 最小 Anchor 面积 × 4.01)` 的非正 Anchor 才标为 Ignore。这样极小脸跨网格缝时可保护邻近 16px Anchor，不会把中大尺度背景屏蔽。没有五点标注的脸仍可参加检测训练。
- Ignore 不参加分类、框回归、五点回归或负样本挖掘。难负样本上限仍为 `7:1`。SSH 只执行一次共享卷积和 BatchNorm，权重结构不变。
- B2 默认随机初始化、250 轮、Batch 32，SGD + Nesterov（momentum `0.9`），仅 BN 参数和 Bias 不衰减。学习率逐 Batch 从 `1e-4` 经 5 轮 warmup 升至 `1e-2`，再线性降至 `1e-4`；CUDA 才开 AMP，先反缩放再将梯度范数裁到 10。用 EMA（decay `0.9999`、tau `2000`）验证和保存推理权重，完整 checkpoint 另含在线模型、优化器、调度器、EMA、GradScaler 和随机状态。旧 B checkpoint 不用于续训 B2。
- 内部选模使用居中等比补边、BGR 均值填充及同步变换后的框坐标计算 AP50。官方 WIDER 分档评估则用原图坐标、同一套 NMS 和评估器，不与内部 AP50 混用。训练尺寸评估没有改变 `128×96` 部署预处理。

## 用户批准后的训练前检查

在 `.54` 的独立 B2 容器内执行。源码与 WIDER FACE 数据只读挂载；输出用全新的目录。先登记 B2 提交、镜像 ID、数据与两份旧权重的 SHA-256，查看 GTX 1060 空闲显存、磁盘、宿主 RAM 和容器共享内存；确认不会影响其他训练任务。不挂载 120 张最终业务测试图。

示例中的环境变量：`TRAIN`、`VAL` 为 WIDER FACE 的 `train`、`val` 目录（都含 `images/` 和 `label.txt`）；`BASE_CODE` 为未改动的实验 B `315e256` checkout，`BASE_PTH` 为第 215 轮最佳权重，`SCRFD_SRC`、`SCRFD_PT` 是已核对的 SCRFD-tiny checkout 和 `ft320-20261015/best.pt`（权重内部为 epoch 200），`OUT` 为本轮预检输出目录。不要使用训练输出目录放预测。

### 1. 单测、精确小脸回放和真实 Anchor 覆盖

```bash
python -m unittest discover -s tests -v
python scripts/check_small_face_replay.py \
  --baseline-source "$BASE_CODE" --train-data "$TRAIN" --weights "$BASE_PTH"
python scripts/check_anchors.py --mode train_aug --data-path "$TRAIN" \
  --num-batches 30 --batch-size 32 --num-workers 8 --report "$OUT/anchors320.json"
python scripts/check_anchors.py --mode deploy_128x96 --data-path "$VAL" \
  --max-images 1000 --report "$OUT/anchors128x96.json"
```

固定抽样和同一增强图回放必须重新测得 `baseline errors=473`、`B2 errors on those anchors=0`，且符合覆盖率与面积限制的 Ignore Anchor 不产生背景梯度；超出范围的 Anchor 不得标为 Ignore。回放固定旧裁剪以隔离监督改动；另用真实 B2 增强统计五个短边区间、三层正样本、GT 最大 IoU、没分配到正样本的 GT，并单独报告 `eligible_unmatched`（最大 IoU 达 `0.2` 但没有正样本）。用该指标区分门槛不足和竞争失败；若非零，先核对是否确实没有可行的唯一分配。另核对 `<8px` 标注确实保留。部署尺寸应仍为 504 个 Anchor。保存两份 JSON 和回放日志。单测还检查三种 GT 排列、Ignore 梯度、超界裁剪、SSH、补边坐标、续训，以及两档 ONNX 结构、输出和解码一致性。

### 2. 统一协议复评两份旧权重

```bash
python evaluate_widerface.py --network mobilenet_v2_0.35 --weights "$BASE_PTH" \
  --wider-txt --fixed-size 320 --no-upscale --dataset-folder "$VAL/images" --save-folder "$OUT/retinaface-old"
python evaluate_widerface.py --scrfd-source "$SCRFD_SRC" --weights "$SCRFD_PT" \
  --wider-txt --fixed-size 320 --no-upscale --dataset-folder "$VAL/images" --save-folder "$OUT/scrfd-old"
```

两次都应输出 3,226 个 TXT。共同规则是 `320×320` 居中补边、不放大小图、置信度 `>0.02`、NMS `0.4`、同一套坐标反算和浮点 `xywh` 导出；颜色顺序、减均值和填充值保持各自训练约定。保留放大能力作为固定尺寸模式默认值；实际比较时两个模型必须同开或同关 `--no-upscale`。导出日志给出实际放大张数 `upscaled` 与不禁用时会放大的张数 `would_upscale`。这是新的统一协议基准，不同于旧 SCRFD 的 NMS `0.45`，不直接套历史 AP。用同一个已安装的官方 WIDER 评估器和 `.mat` 目录分别算 Easy/Medium/Hard，保留两组日志。SCRFD 历史 `.pt` 含整个序列化模型，只能加载来源和哈希已核对的文件。RetinaFace 的变尺寸评估另用 `--wider-txt --target-size 1600 --max-size 2150`，不与固定 320 的比较混用。

### 3. Batch 32 CUDA 冒烟，只跑第一轮

```bash
python -u train.py --network mobilenet_v2_0.35 \
  --train-data "$TRAIN" --val-data "$VAL" --save-dir "$OUT/smoke" \
  --batch-size 32 --num-workers 8 --epochs 250 --stop-after-epoch 1 \
  --learning-rate 1e-2 --min-learning-rate 1e-4 --warmup-epochs 5 \
  --lr-schedule linear --weight-decay 5e-4
```

要求完成真实 WIDER 训练集的一整轮（原数据 12,876 张，以 `drop_last=True` 应为 402 步），完成独立验证，损失和有效更新的梯度有限，检查 AMP 跳步数量、稳定阶段单步耗时、有无 OOM 和 checkpoint 能否读取。只有实际看到单步明显变慢，才另做实验核对匹配中的逐图 CPU 排序开销。用该轮 EMA 权重在两个尺寸复核前向、ONNX 与解码；只有全部检查通过、并取得用户明确启动批准，才以新 `--save-dir` 去掉 `--stop-after-epoch` 开始正式 250 轮。不要把冒烟目录或权重当成正式产物。
