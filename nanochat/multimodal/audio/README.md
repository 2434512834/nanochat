# 语音转录和声音分类

标准库读取单声道或立体声 16 位 PCM WAV，采样率 8–96 kHz，最长 60 秒。先下混、重采样到 16 kHz，再取 25 ms Hann 窗和 10 ms 帧移的 64 维 log1p 频谱，双向 GRU 输出时序表征。`Encoder()(x)` 接收 [B,T,64]。配置 `asr.json` 使用字符 CTC 和贪心解码，整句准确率之外返回字符编辑错误率 cer。序列必须容得下全部字符和相邻重复间的空白。改用 `sound.json` 即按声音类别训练，例如鸟鸣和雨声。未提供预训练语音权重或流式识别。

## 数据和命令

在仓库根目录用 WSL Linux 的项目 Python 运行。只需基础项目依赖。清单为 UTF-8 JSONL，路径相对于清单所在目录，媒体必须位于该目录内。示例需自备对应文件。

```jsonl
{"audio":"morning.wav","label":"早上好"}
{"audio":"evening.wav","label":"晚上好"}
```

```bash
python -m nanochat.multimodal.audio train --config configs/multimodal/audio/asr.json --data train.jsonl --out audio.pt --device cuda
python -m nanochat.multimodal.audio infer --checkpoint audio.pt --data predict.jsonl --device cuda
python -m nanochat.multimodal.audio evaluate --checkpoint audio.pt --data heldout.jsonl --device cuda
python -m nanochat.multimodal.audio train --config configs/multimodal/audio/asr.json --data train.jsonl --resume audio.pt --out audio-next.pt --device cuda
```

默认 CPU。也可调用独立的 `nanochat.multimodal.audio.train`、`.infer`、`.evaluate`。推理时可省略 label。训练按行顺序每条更新一次，分类训练至少需要两个不同类别。单文件不超过 64 MiB，解码后整组张量合计不超过 512 MiB。适合本地短训。用 `--epochs` 指定新训练的轮数，默认 1。续训须保留相同配置、清单、媒体和学习率，另选尚不存在的输出路径。评估的 `train_media_overlap` 统计与训练媒体字节相同的样本数，非零时须单独说明重叠情况，零值也不能排除近重复。

## 接入语言模型

```python
from nanochat.multimodal.audio.data import SPEC
from nanochat.multimodal.runner import restore

model, state = restore(SPEC, "audio.pt")
encoder = model.encoder
```

特征格式为 [batch, time, width]。当前为小型 FP32 监督模型，短训验证不代表真实任务泛化效果。
