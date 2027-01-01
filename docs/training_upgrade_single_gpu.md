# 单卡默认训练方案改造验收（阶段性）

本地代码为准；未访问或修改 GitHub 远端。基线提交为
`e900c587495d74bd831ca54bd55d7a02fd90ccef`。旧版快照在本地分支
`legacy/training-before-20261229-e900c587`，新实现位于
`feat/training-defaults-e900c587`，首次实现提交为
`7995369dca6b99ec480affe04152304afc6fb698`。本文记录实际执行的工程测试；小样本训练不构成模型质量验收。

## 本轮实现

- BASE 新运行默认采用有界窗口 OBFD，按长度从大到小稳定选择完整文档，长文档保留连续偏移；独立文档掩码沿用现有路径。OBFD 的 dataloader 状态版本为 3，旧 `fifo_bestfit_v1` 状态保持版本 2 并只按原算法精确恢复。`--packing-policy=fifo_bestfit` 可显式选择旧策略。
- SFT 新运行默认 `bfd`，使用原有完整对话的有界 Best Fit Decreasing 实现，保留 `best_fit`、`epoch_first` 旧配置的精确恢复校验。
- CPT 的 profile 先展开再用于来源审计、正式计划中的 Replay gate 与 data guard 检查；显式参数继续覆盖 profile。所选 profile 的路径、preset 和文件 SHA256 写入训练配置，恢复时拒绝同路径内容变更；重复 JSON 键在解析时拒绝。
- 条件蒸馏传递验证角色，长上下文预检要求主 Train 的真实满长样本，分步 RLVR 先检查完整答案格式再按最终答案判分。
- CPT FIM 默认仅作用于主 Train。`--fim-source` 可显式指定其他来源；正式 MID 配方写入来源约束，并将该语义绑定到 checkpoint。旧 FIM checkpoint 应在精确恢复前拒绝新策略。
- RLVR 保留原始验证奖励与辅助评分两个分量。纯可验证组若原始奖励无差异，辅助评分或长度惩罚均不能制造有效更新；普通和进阶 policy 路径分别有回归测试。
- ModelScope LCCC 小样本脚本从已准入的 Parquet 按需读取，输出 Train 1,024、Val 128、Test 128 条，保留原始来源和文档字段。实际 tokenizer 计数和 SHA256 见 [小样本 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_subset_actual.json)。

## 云端条件与实际结果

云端是一张 RTX 3090，PyTorch `2.4.0+cu121`，以 `scripts/cloud_torch24_compat/sitecustomize.py` 兼容层执行；这不能替代目标 PyTorch 2.9.1 或本地 RTX 4060 Ti 的性能结论。模型 2,203,648 参数，真实 tokenizer 词表 16,384，SDPA、BF16、128 token 上下文。源文件为 ModelScope `OmniData/LCCC` 的 `raw/LCCC-base-split.zip`，修订 `f10e2a940db862dd744a4f92faa4c90f58f4c567`，SHA256 为 `f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886`。此次复用已下载并准入的数据，未再次下载全集。

BASE 2 次真实更新的 loss 为 9.704784、9.703946，峰值 allocated/reserved 为 305.91/520 MiB。第二次更新观测到 6,452 有效 token/s，但不足以给出稳态吞吐结论。Checkpoint 明确记录 `obfd_window_v1`、状态版本 3。SFT 1 次真实更新的 loss 为 9.702152，提交 51 个有效监督 token，峰值 295.45/520 MiB，checkpoint 记录 `bfd`。SFT 验证集资格为 `missing_task_coverage`，未晋级为质量通过。

另以同一真实小样本做单卡 CUDA BF16 四步对照：完整运行与第 2 步退出后重新加载继续运行，在第 4 步的模型、优化器、数据游标、循环状态和验证状态均逐项一致；最大绝对差为 0。详见 [续训 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_resume_actual.json)。

在同一小样本上对旧 FIFO Best Fit 与新 OBFD 做了热 token 缓存、CPU 有限遍历的三次配对打包测量。两者均精确消费 1,024 篇及 38,869 个正文 token；OBFD 的 padding 从 609 降至 559，按有效 token 计算的中位吞吐从 266,041 升至 272,652 token/s，比例 1.0249。此结果仅测数据打包，不代表模型训练吞吐或长期显存收益。详见 [配对基准 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_packing_pair_actual.json)。

修复前 B01–B04 定向测试 8 失败，修复后 8 通过。随后 37 项打包与正式预设测试、46 项 SFT 与预设测试、38 项 FIM 路由测试分别通过。受影响单卡回归为 **175 通过、3 排除、0 失败**；RLVR 回归为 **74 通过、2 排除、0 失败**，另有进阶无信号拒绝测试通过。训练调度扩展回归有 61 通过、9 跳过、3 失败；3 项因云端 Torch 2.4 缺少 `torch.compiler.set_stance`，启用专用兼容层后定向重跑 3 项全通过。此前另一轮较宽回归曾有 56 通过、8 失败：6 项为多进程测试（本轮按用户要求不验收多卡），2 项依赖云端缺失的 `/usr/bin/bwrap`。完整原始计数见 [结果 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_actual.json)，云端日志位于 `/hy-tmp/training-upgrade/`。

正式窗口的 B08 父模型绑定曾拒绝 RLVR/SFT 来源，尽管 SFT 入口允许。现在这两类来源走原有模型-only 导出及 checkpoint ID 校验；SFT 来源会分配独立输出标签，避免覆盖 `imported-parent`。新增测试实际保存并导出小模型检查点，验证绑定与旧 ID 拒绝；正式窗口模块 40 通过，连同后训练、门槛和输入完整性测试在单卡 eager SDPA 下为 116 通过、6 项排除。云端默认 FA2 缺少 `flash_attn`；指定 SDPA 后，Torch 2.4 Inductor 又在 loss/grad 的 `immutable_dict` 上编译失败，3 项 CUDA 测试均未通过该编译路径；禁用 Dynamo 后这 3 项全部通过。未取得已晋级的真实 RLVR 父模型，因此正式 RLVR→SFT 全流程仍未验收。命令、失败及日志位置见 [B08 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_b08_actual.json)。

## 复现命令

单卡对照可用 `python -m scripts.accept_4060ti_dense --root RUN`；单独验证 LCCC 恢复使用 `python -m scripts.accept_lccc_resume --help`。此前的云端工程验证记录了 OBFD、BFD 和逐项一致的续训结果。[历史验证 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_full_recipe_actual.json)

在云端仓库 `/hy-tmp/nanochat`、已准入数据 `/hy-tmp/lccc-derived-v1/lccc_base` 与 tokenizer `/hy-tmp/lccc-run1/tokenizer` 存在时：

```bash
set -euo pipefail
export PYTHONPATH=/hy-tmp/nanochat/scripts/cloud_torch24_compat:/hy-tmp:. NANOCHAT_OFFLINE=1
python -m scripts.prepare_modelscope_lccc_acceptance \
  --accepted-dataset /hy-tmp/lccc-derived-v1/lccc_base \
  --tokenizer-dir /hy-tmp/lccc-run1/tokenizer \
  --output /hy-tmp/training-upgrade/lccc-small-v1 \
  --train-rows 1024 --val-rows 128 --test-rows 128 \
  --modelscope-revision f10e2a940db862dd744a4f92faa4c90f58f4c567 \
  --source-archive-sha256 f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886
mkdir -p /hy-tmp/training-upgrade/base-smoke/tokenizer
cp /hy-tmp/lccc-run1/tokenizer/* /hy-tmp/training-upgrade/base-smoke/tokenizer/
export NANOCHAT_BASE_DIR=/hy-tmp/training-upgrade/base-smoke
python -m scripts.base_train \
  --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 \
  --device-type=cuda --training-mode=single --compute-dtype=bfloat16 \
  --attention-backend=sdpa --depth=2 --aspect-ratio=32 --head-dim=64 \
  --attention=mha --text-profile=plain --max-seq-len=128 --ffn-align=64 \
  --device-batch-size=1 --total-batch-size=128 --num-iterations=2 \
  --model-tag=defaults-smoke --model-seed=42 --data-shuffle-seed=42 \
  --eval-every=1 --eval-final-only --eval-tokens=4096 --core-metric-every=-1 --sample-every=-1 \
  --save-every=1 --cuda-graph=off --compile-projection=off --compile-rmsnorm=off \
  --tune-gemm=off --grouped-gemm=off --moe-fusion=off --fused-ce=off
base_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" defaults-smoke base)
[[ $base_step =~ ^[1-9][0-9]*$ ]]
python -m scripts.chat_sft \
  --device-type=cuda --training-mode=single --compute-dtype=bfloat16 \
  --attention-backend=sdpa --model-step="$base_step" --init-model-tag=defaults-smoke \
  --model-tag=defaults-sft --load-optimizer=0 \
  --sft-dataset-path=/hy-tmp/training-upgrade/lccc-small-v1 \
  --mmlu-epochs=0 --gsm8k-epochs=0 --num-iterations=1 \
  --max-seq-len=128 --device-batch-size=1 --total-batch-size=128 \
  --eval-every=-1 --eval-tokens=4096 --save-every=1 --cuda-graph=off \
  --min-val-examples=1 --min-val-targets=1 --min-val-task-examples=1
python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" defaults-sft sft
python -m scripts.accept_lccc_resume \
  --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 \
  --tokenizer-dir /hy-tmp/lccc-run1/tokenizer \
  --work /hy-tmp/training-upgrade/obfd-resume-gpu \
  --device cuda --compute-dtype bfloat16
python -m scripts.bench_packing_policy \
  --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 \
  --tokenizer-dir /hy-tmp/lccc-run1/tokenizer \
  --cache-dir /hy-tmp/training-upgrade/packing-cache \
  --output /hy-tmp/training-upgrade/packing_pair_actual.json \
  --sequence-len 128 --buffer-size 64 --repeats 3
```

小样本集需要足够多的验证任务才能做正式质量晋级。完整 CPT、长上下文、冷启动、蒸馏、RLVR、模式融合和 DPO 路线可参考 `configs/training/formal_cycle.json` 及已有入口；本轮没有其各自所需的领域、教师、偏好和封存评测数据，不能标为 T0–T6 全部通过。百万 token 默认 OBFD、完整新旧性能配对、RTX 4060 Ti 与 PyTorch 2.9.1 仍待实际执行。历史百万 token、QSA 与 BF16 记录保留在 [长上下文结果](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/long_context_actual.json)，其中 BF16 梯度等价仍未通过。
