# 图片分类与表征

以原有 `nanochat.vision.load_image` 修正 EXIF、等比补边、转换为 [-1,1] 的 RGB。复用 VisionEncoder 的空间 patch 与 SDPA，通过有监督分类学习图片表征。默认 32×32、8×8 patch、宽度 32。调用 `Encoder()(x)` 传入 [B,3,32,32]，获得 [B,16,32]。未包含文生图。

## 数据和命令

在仓库根目录用 WSL Linux 的项目 Python 运行。额外依赖 Pillow，验证版本为 13.0.0。清单为 UTF-8 JSONL，路径相对于清单所在目录，媒体必须位于该目录内。示例需自备对应文件。

```jsonl
{"image":"apple.png","label":"苹果"}
{"image":"pear.jpg","label":"梨"}
```

```bash
python -m nanochat.multimodal.image train --config configs/multimodal/image/classification.json --data train.jsonl --out image.pt --device cuda
python -m nanochat.multimodal.image infer --checkpoint image.pt --data predict.jsonl --device cuda
python -m nanochat.multimodal.image evaluate --checkpoint image.pt --data heldout.jsonl --device cuda
python -m nanochat.multimodal.image train --config configs/multimodal/image/classification.json --data train.jsonl --resume image.pt --out image-next.pt --device cuda
```

默认 CPU。也可调用独立的 `nanochat.multimodal.image.train`、`.infer`、`.evaluate`。推理时可省略 label。训练按行顺序每条更新一次，分类训练至少需要两个不同类别。单文件不超过 64 MiB，解码后整组张量合计不超过 512 MiB。适合本地短训。用 `--epochs` 指定新训练的轮数，默认 1。续训须保留相同配置、清单、媒体和学习率，另选尚不存在的输出路径。评估的 `train_media_overlap` 统计与训练媒体字节相同的样本数，非零时须单独说明重叠情况，零值也不能排除近重复。

## 接入语言模型

```python
from nanochat.multimodal.image.data import SPEC
from nanochat.multimodal.runner import restore

model, state = restore(SPEC, "image.pt")
encoder = model.encoder
```

特征格式为 [batch, time, width]。当前为小型 FP32 监督模型，短训验证不代表真实任务泛化效果。
