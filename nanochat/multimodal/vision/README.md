# 视觉识别与图表问答

配置 `ocr.json` 以行主序空间 patch 做字符 CTC 识别，默认 16 个时间步。标签长度加相邻重复次数不能超过时间步。评估返回整串准确率及字符编辑错误率 cer。分类使用 `classification.json`。切换到 `vqa.json` 或 `chart.json` 时，每行还必须提供 question，例如 `{"image":"bars.png","question":"哪侧柱子更高？","label":"左"}`。GRU 按 UTF-8 字节序列编码问题（最多 512 字节），调制每个空间向量。两种问答为监督式封闭答案分类，适于有标注的小型图文或图表数据，未引入通用开放问答权重。默认 `Encoder()(x, question)` 输入 [B,3,32,32] 和 [B,L] 字节值加 1、右侧补 0 的问题，可省略问题。

## 数据和命令

在仓库根目录用 WSL Linux 的项目 Python 运行。额外依赖 Pillow，验证版本为 13.0.0。清单为 UTF-8 JSONL，路径相对于清单所在目录，媒体必须位于该目录内。示例需自备对应文件。

```jsonl
{"image":"word1.png","label":"杭州"}
{"image":"word2.png","label":"上海"}
```

```bash
python -m nanochat.multimodal.vision train --config configs/multimodal/vision/ocr.json --data train.jsonl --out vision.pt --device cuda
python -m nanochat.multimodal.vision infer --checkpoint vision.pt --data predict.jsonl --device cuda
python -m nanochat.multimodal.vision evaluate --checkpoint vision.pt --data heldout.jsonl --device cuda
python -m nanochat.multimodal.vision train --config configs/multimodal/vision/ocr.json --data train.jsonl --resume vision.pt --out vision-next.pt --device cuda
```

默认 CPU。也可调用独立的 `nanochat.multimodal.vision.train`、`.infer`、`.evaluate`。推理时可省略 label。训练按行顺序每条更新一次，分类训练至少需要两个不同类别。单文件不超过 64 MiB，解码后整组张量合计不超过 512 MiB。适合本地短训。用 `--epochs` 指定新训练的轮数，默认 1。续训须保留相同配置、清单、媒体和学习率，另选尚不存在的输出路径。评估的 `train_media_overlap` 统计与训练媒体字节相同的样本数，非零时须单独说明重叠情况，零值也不能排除近重复。

## 接入语言模型

```python
from nanochat.multimodal.vision.data import SPEC
from nanochat.multimodal.runner import restore

model, state = restore(SPEC, "vision.pt")
encoder = model.encoder
```

特征格式为 [batch, time, width]。当前为小型 FP32 监督模型，短训验证不代表真实任务泛化效果。
