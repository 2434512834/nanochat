# WSL 单机复现手册

对应 [验收报告](../变更记录/FULL_DEVELOPMENT_REPORT.md)。以下是从头复跑用的短命令，按顺序执行。每次创建新目录。硬件为单张 4060 Ti。测试小模型与本地开发题用于验证工程路径，不能作为正式质量报告。训练时请保持源码稳定，归档保护会拒绝发生变化的文件。

## 环境和输入

```bash
cd /mnt/d/Python/nanochat
set -e
source ~/.venvs/nanochat-fa2-cu128/bin/activate
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 TORCHDYNAMO_DISABLE=1
export R="$(mktemp -d)"
D=outputs/full_development_01a2afb7
cp -r "$D/fixtures/." "$R/"
head -n 64 data/mid/knowledge.jsonl > "$R/train.jsonl"
head -n 16 data/mid/code_val.jsonl > "$R/val.jsonl"
mkdir "$R/student"
cp -r outputs/skill_transfer_v2_1226/tokenizer "$R/student/"
export PYTHONPATH="$PWD"
```

以下是本次临时依赖的复现方法，使用已有 Linux 环境和离线缓存。Qwen、图像和视频分别在对应步骤前加载，纯文本路径不依赖 Pillow、PyAV 或 PEFT。若离线缓存已失效，需事先提供这些兼容版本。

```bash
uv pip install --offline --no-deps --target "$R/qwenlib" --python "$(which python)" \
  transformers==4.57.6 tokenizers==0.22.2 accelerate==1.12.0 peft==0.18.1 \
  bitsandbytes==0.49.2 safetensors==0.8.0 psutil==7.2.2
uv pip install --offline --no-deps --target "$R/medialib" --python "$(which python)" pillow==13.0.0 av==19.1.0
```

## A01、A02、A04 和 A05

输入为 UTF-8 JSONL，每行要求 text，可提供 domain。缺省按汉字比例分 zh 或 other。默认质量下限 0.55，排除 E 桶。归一化四字符片段的近重阈值为 0.8，跨分区重叠会中止。可用 `--quotas '{"zh":32,"other":4}'` 指定训练条数，供给不足即失败。程序在内存中检查小批语料，写入前后复核原始字节和实际读取路径。排除原因见 excluded.jsonl。

```bash
python -m scripts.corpus_release --out "$R/zh" --train "$R/train.jsonl" --val "$R/val.jsonl" > "$R/release.log"
pin=$(python -c 'import sys,json;print(json.load(sys.stdin)["sha256"])' < "$R/release.log")
python -m scripts.corpus_release --out "$R/zh" --verify "$pin"
NANOCHAT_BASE_DIR="$R/student" NANOCHAT_DTYPE=float32 python -m scripts.base_train --dataset-path="$R/zh" --model-tag=student1024 \
  --device-type=cuda --attention-backend=sdpa --depth=1 --aspect-ratio=64 --head-dim=64 \
  --attention=mha --window-pattern=L --max-seq-len=1024 \
  --ffn-align=64 --embedding-precision=C --device-batch-size=1 --total-batch-size=1024 \
  --num-iterations=2 --packing-buffer-size=4 --eval-every=-1 --eval-tokens=0 --sample-every=-1 \
  --core-metric-every=-1 --save-every=1 --cuda-graph=off --compile-projection=off \
  --compile-rmsnorm=off --fused-ce=off --tune-gemm=off \
  --residual-mode=learned --residual-gate-probe-every=1 --track-packed-refs
python -m scripts.lifecycle_smoke "$R/cycle"
python -m scripts.lifecycle_receipt "$R/cycle" --out "$R/lifecycle.json"
```

外部复核应使用发布时独立保存的摘要。生命周期入口另建微型模型，与 13K 词表学生是两个实验。若执行期间源码有并发修改，先查明差异再按原入口的 `--resume` 约束恢复。另见 [生命周期](../变更记录/a04_a05_lifecycle.md) 和 [A06–10 交叉课程](../../实验报告/模型与能力验证/a06_a10_learning.md)。

## A11、A15 和 A16

每行 messages 为规范的交替对话，以 assistant 结束。每个助手轮次按真实历史单独编码一次。NF4 冻结底座，只训练 q_proj 和 v_proj 的适配参数。恢复时 steps 为累计步数。语料库每行仅含唯一 id 和 text。无模型参数时只返回检索结果。带模型时按字符一至三元 TF-IDF 余弦排序，最多重写四次，默认一次。引用需要匹配候选文档的逐字区间，字符下标为左闭右开。可能引用了无关句子，仍需评估答案语义。

```bash
export PYTHONPATH="$R/qwenlib:$PWD"
Q="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
python -m scripts.qwen_turn_sft --model "$Q" --data "$R/dialogue.jsonl" --out "$R/turns" --steps 1
python -m scripts.qwen_turn_sft --model "$Q" --data "$R/dialogue.jsonl" --out "$R/turns" --steps 2 --resume "$R/turns/step-1"
python -m scripts.qwen_turn_sft --model "$Q" --data "$R/dialogue.jsonl" --out "$R/turns-reference" --steps 2
python -m scripts.grounded_answer --documents "$R/library.jsonl" --query '北岸图书馆的借阅期限是多久？' \
  --qwen --model "$R/turns/step-2" --step 2 --device cuda --budget 80 -k 1
export PYTHONPATH="$PWD"
```

## A12–14

13K 指分词器词表数。教师响应为仓库已有离线包。预检最大序列和有效目标后，使用原生 response CE。下面的五个偏好实验使用同一个蒸馏检查点。KTO 学习带 desirable 标签的单个回复，验证用一致的偏好对。逐段核验要求检查点、父链和原始数据路径可用。为观察每次更新，短实验每步保存。

```bash
teacher=data/teachers/qwen4_35b_a3b
python -m scripts.post_training_audit "$R/student/base_checkpoints/student1024" --step 2 --teacher "$teacher" --preflight
python -m scripts.distill_train --source-dir "$R/student/base_checkpoints/student1024" --source-step 2 --output-dir "$R/kd1024" --train data/teachers/qwen4_35b_a3b/train.jsonl --validation data/teachers/qwen4_35b_a3b/validation.jsonl --steps 2 --max-seq-len 1024 --device cuda --cuda-graph off --data-guard reject --response-active-only --save-every 1
python -m scripts.post_training_audit "$R/kd1024" --step 2 --teacher "$teacher"
common=( --source-dir "$R/kd1024" --source-step 2 --steps 2 --device cuda --cuda-graph off --data-guard reject --save-every 1 )
for mode in dpo ipo simpo orpo kto; do
 train="$R/pair-train.jsonl"; if [ "$mode" = kto ]; then train="$R/kto-train.jsonl"; fi
 python -m scripts.chat_dpo "${common[@]}" --preference "$mode" --train "$train" --validation "$R/pair-val.jsonl" --output-dir "$R/$mode"
 python -m scripts.post_training_audit "$R/$mode" --step 2
done
```

初始学生未能稳定生成有终止标志的短答案。两个小规模复制阶段让采样能产生可验证的长短差异。奖励只检查恰好两个字符，不代表知识正确性。保留无有效梯度时的保护。

```bash
python -m scripts.distill_train --source-dir "$R/kd1024" --source-step 2 --output-dir "$R/copy" --train "$R/copy-train.jsonl" --validation "$R/copy-val.jsonl" --steps 48 --lr 0.004 --save-every 12 --data-guard reject --device cuda --cuda-graph off --response-active-only
python -m scripts.distill_train --source-dir "$R/copy" --source-step 48 --output-dir "$R/copy2" --train "$R/copy-train.jsonl" --validation "$R/copy-val.jsonl" --steps 96 --lr 0.004 --save-every 48 --data-guard reject --device cuda --cuda-graph off --response-active-only
python -m scripts.rlvr_train --source-dir "$R/copy2" --source-step 96 --steps 2 --device cuda --cuda-graph off --data-guard reject --save-every 1 --advantage grpo --verifier instruction --train "$R/length-train.jsonl" --validation "$R/length-val.jsonl" --reply-budget 8 --group-size 24 --min-active-trajectories 2 --output-dir "$R/grpo-final"
python -m scripts.post_training_audit "$R/grpo-final" --step 2
```

## A03 和 A24

练习题已公开归档。正式使用时应由独立评分方持有私有题库及预先固定的摘要，预测方只拿 public.json。提供所有相关训练文件，污染审计范围局限于实际传入的文件。预测输出绑定公开题摘要和模型身份。评分要求相同预算和完整题号，输出 JSON 和转义的离线 HTML。

```bash
fixed=( --suite "$R/blind.jsonl" --sha256 "$(sha256sum "$R/blind.jsonl" | cut -d' ' -f1)" --train "$R/train.jsonl" data/teachers/qwen4_35b_a3b/train.jsonl )
python -m scripts.blind_compare export "${fixed[@]}" --out "$R/public.json"
for model in student/base_checkpoints/student1024 kd1024; do
 python -m scripts.blind_compare predict --public "$R/public.json" --model "$R/$model" --step 2 --budget 6 --device cuda --out "$R/$model.run"
done
python -m scripts.blind_compare score "${fixed[@]}" --runs "$R/student/base_checkpoints/student1024.run" "$R/kd1024.run" --out "$R/comparison"
```

## A17–23

[上下文](../变更记录/a17_native_context.md)、[效率 A/B](../../实验报告/训练性能与显存/a18_efficiency.md) 和 [独立媒体](../变更记录/a19_a22_media.md) 记录了各自的运行参数。四个独立入口的清单格式分别见 [图片](../../nanochat/multimodal/image/README.md)、[视觉](../../nanochat/multimodal/vision/README.md)、[音频](../../nanochat/multimodal/audio/README.md)、[视频](../../nanochat/multimodal/video/README.md)。

A23 在 BOS 后按固定模态顺序插入投影后的媒体特征，训练目标右移相同长度，新增位置不计入监督。仅在预填充传入特征，后续缓存按单 token 推进。每个训练样本需要 prompt、response、media，推理可省 response。每例支持配置中的非空模态子集。编码器配置可加 checkpoint 字段加载对应组件保存文件，路径相对配置所在目录，配置必须一致。独立模型的任务头不参与联合训练。联合保存包含投影、解码器、编码器、优化器以及 CPU 和 CUDA 随机状态，恢复按整轮追加，需保持数据和设备一致。当前生成只支持单请求贪心解码。

```json
{"prompt":"哪个柱子更高？","response":"左侧","media":{"image":{"image":"A.png"},"vision":{"image":"bars-0.png","question":"哪个柱子更高？"},"audio":{"audio":"220.wav"},"video":{"video":"0.mp4"}}}
```

```bash
export PYTHONPATH="$R/medialib:$PWD"
fargs=( --source "$R/kd1024" --step 2 --data "$R/media/samples.jsonl" --device cuda )
python -m scripts.media_fusion "${fargs[@]}" --config configs/multimodal/fusion.json --epochs 1 --out "$R/joint-start"
python -m scripts.media_fusion "${fargs[@]}" --resume "$R/joint-start" --out "$R/joint-resumed"
python -m scripts.media_fusion "${fargs[@]}" --load "$R/joint-resumed" --max-tokens 4
python -m scripts.media_fusion "${fargs[@]}" --config configs/multimodal/fusion.json --epochs 2 --out "$R/joint-reference"
```

## A25–30

```bash
CUDA_VISIBLE_DEVICES="" python -S -m scripts.distributed_plan --config configs/distributed/example.json --dry-run --out "$R/plan"
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider --tb=short -rs tests/test_{release_and_blind,grounded_answer,post_training_audit,turn_sft,media_fusion}.py tests/test_{multimodal_image,multimodal_vision,multimodal_audio,multimodal_video,vision_chat,qwen4_teacher,zh_crossed,lifecycle_receipt,probe_native_context}.py
python -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_{base_four_step_resume,mid_budget,vision_chat,engine,checkpoint_manager,policy_algorithms,training_routes,moe_post_training,moe_router_updates,moe_topk_gradient,moe_fp16_combine,moe_grouped,sdpa_window,bf16_gqa_inference,qwen_runtime,qwen_optimizations,qwen_fixes,context_policy,context_eval,probe_native_context,fixed_eval,corpus_inventory,zh_revision,base_optimizer_regressions,cache_owner}.py
```

最后一组实际在独立 WSL 文件副本中执行，分别隐藏和开放单张 GPU。副本保留 tests 所依赖的原始 JSONL 和项目配置，避免源码在运行中变化。未执行整仓无筛选 pytest。分布式的具体矩阵及纯函数命令见 [静态规划与恢复](../变更记录/a25_a29_static.md)。
