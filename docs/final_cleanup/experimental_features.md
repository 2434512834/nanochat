# 实验边界和重跑方法

## 决策标准

1. 数值或恢复不合格时禁止晋级。正确性保护即使有开销也保留。
2. 多轮配对稳定超过 3% 且无质量退化才优先默认启用。1% 至 3% 综合显存、稳定性和维护成本决定。
3. ±1% 内无明确证据时不开新增复杂分支。均值、配对变化、中位数、CV、尾延迟及不确定性一起看。样本不足时不作稳定退化结论。
4. 吞吐下降且节省显存可留作选项。只有稳定变慢且无其他价值，或旧实现在当前契约已完全失效，排除依赖后才删。
5. 研究特性留在实验路径。端到端结论需限定数据、GPU、批量、形状、执行开关、预热和测量阶段。

## A800 重跑

使用离线 Linux 环境，在空的试验目录放入同一工作区清理前后两个源码目录 base 与 src。固定 CUDA_VISIBLE_DEVICES 为同一张 A800。两份代码使用同一 Python 虚拟环境。把本目录的 bench.py 和 pairs.sh 放在试验目录。默认数据是 /hy-tmp/datasets/LCCC-Base/parquet/lccc_base，分词器是 /hy-tmp/lccc-bpe/tokenizer。预留足够临时空间。脚本不覆盖旧 pairs 目录。

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 NANOCHAT_DTYPE=bfloat16
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
export TORCH_COMPILE_DISABLE=1
bash pairs.sh
cd src
export PYTHONPATH="$PWD" NANOCHAT_TRAIN_PYTHON="$(command -v python)"
bash runs/ampere.sh a800 --plan --no-teacher > ../plan.json
python -m scripts.muon_d32_audit --plan ../plan.json --output ../d32 --chunks 0 4 --budget 400
CUBLAS_WORKSPACE_CONFIG=:4096:8 NANOCHAT_STRICT_REPLAY=1 NANOCHAT_AUDIT_TENSORS=1 \
python -m scripts.muon_d32_audit --plan ../plan.json --output ../strict --chunks 0 4 --budget 550
```

pairs.sh 交替执行 A/B 与 B/A，每个进程单独加载代码、构造模型和读取语料。D32 探针开启两步试验限制。不要把普通完整计划当成预检直接运行。正式 100+100 步 × 两臂 × 10 进程若按 D32 的约 38 秒每步估算，只算更新也要约 42 GPU 小时，本轮没有启动该长期作业。

## 本机模型和执行器

在 WSL 项目根目录设置 BASE 指向 dsa_4096_new 目录，Z 指向包含 sft1 和 sft2 的旧实验目录。OUT 使用一个全新目录。这里的公开题面也可以直接用 outputs/final_cleanup/public。旧语料里的 router 文件含参考，不能传给纯模型作题面。

```bash
export PYTHONPATH="$PWD" NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1
D=docs/final_cleanup
mkdir "$OUT"
python -m data.zh_skills.build "$OUT/set"
python "$D/overfit.py" "$BASE" "$OUT/overfit.jsonl"
python "$D/overfit.py" "$BASE" "$OUT/lower.jsonl" --lr 0.0001 --fixed --tasks copy reverse case digits --sizes 8 32 128
python "$D/overfit.py" "$BASE" "$OUT/extended.jsonl" --lr 0.00003 --tasks copy reverse case digits --sizes 8 32 --updates 512
python "$D/sensitivity.py" "$BASE" "$Z" "$OUT/sensitivity.jsonl"
NANOCHAT_DTYPE=bfloat16 python "$D/diagnose.py" "$OUT/set" "$Z" "$OUT/pure"
NANOCHAT_DTYPE=float32 python "$D/diagnose.py" "$OUT/set" "$Z" "$OUT/pure32"
python -m data.zh_skills.free "$Z/sft2" 3000 "$OUT/set" test "$OUT/free.jsonl" --router
python -m data.zh_skills.intent "$OUT/set" "$OUT/tool"
python -m data.zh_skills.evaluate "$OUT/set" test "$OUT/tool/test.predictions.jsonl" --router --guarded "$OUT/guarded.jsonl"
python -m data.zh_skills.evaluate "$OUT/set" test "$OUT/free.jsonl" --router
```

最后一项在精确门槛失败时以非零退出。本轮生成时还在独立目录仅保留 manifest 和 router_prompts，计分时再读参考集。诊断脚本在解码完成后核验训练数据字节和标签。本轮未在工具程序中禁用结束符，也未设置强制最小输出长度。

交付目录中的 verify.tar.gz 保存了本轮云端对照使用的两份源码和计划，bench.tar.gz 保存了当时的测量入口，integration.tar.gz 为第一批并发修改及后续修复的增量。若要重放，请在新空目录解包，保持基准快照和集成快照分开。
