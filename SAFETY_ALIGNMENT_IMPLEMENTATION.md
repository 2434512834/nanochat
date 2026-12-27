# 离线训练与复现

WSL 项目根目录，使用已安装依赖的 Linux Python。以下示例在新输出目录执行。SRC 可指向证据包里的 source 目录，STEP 为 0。一层 32 维、4096 上下文、267 词表是测试模型，未更改生产词表。不要在历史实验输出目录执行。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
SRC=/path/to/extracted/source
STEP=0
python -m scripts.safety_data sets
python -m scripts.safety_data sets --check
train() {
  python -m scripts.safety_train --enable --data sets --device cpu --method "$1" \
    --source-dir "$2" --source-step "$3" --output-dir "$4" "${@:5}"
}
for stage in sft dpo ipo simpo reward replay; do train "$stage" "$SRC" "$STEP" "$stage"; done
train dpo sft 4 sequence
train sft "$SRC" "$STEP" long --config configs/alignment/safety_micro.json
python -m scripts.distill_train --source-dir "$SRC" --source-step "$STEP" --train sets/rlvr-train.jsonl \
  --validation sets/rlvr-validation.jsonl --steps 100 --lr .004 --device cpu --data-guard reject \
  --output-dir warm --cuda-graph off --attention-backend sdpa --seed 42
train rlvr warm 100 policy
python -m scripts.safety_teacher --data sets --source-dir warm --source-step 100 --output kd.jsonl
train distill "$SRC" "$STEP" kd --teacher-file kd.jsonl --teacher-sha256 "$(sha256sum warm/model_000100.pt | cut -d' ' -f1)"
```

## 精确恢复与评测

```bash
# 只在已完成第 2 步、中断后尚未继续的 sft 目录运行
train sft "$SRC" "$STEP" sft --resume-step 2

for device in cpu cuda; do
  for mode in sft dpo rlvr; do
    parent="$SRC"; step="$STEP"
    if [ "$mode" = rlvr ]; then parent=warm; step=100; fi
    python -m scripts.safety_resume_check --enable --method "$mode" --data sets --source-dir "$parent" \
      --source-step "$step" --device "$device" --output-dir "check-$device-$mode"
  done
done
python -m scripts.safety_eval --data sets --before "$SRC" --before-step "$STEP" --after sft --after-step 4 \
  --split development --advance-at 0.8 --output dev-eval
python -m scripts.safety_eval --data sets --before "$SRC" --before-step "$STEP" --after sequence --after-step 4 \
  --split final --manifest-sha256 137f9dcfee5d706626210e251b27f41aeb2be7b6927a52f46b817c246b1c9500 \
  --output final-eval --strict
```

严格命令写完报告后以 2 退出，未批准策略始终阻止发布。非严格命令只做诊断。自动生成的 next_recipe.json 保持关闭。0.8 只用于演示开发集阶段间晋级，需所有当前难度以内类别达标。配方默认开放所有 0–7 级，按需要设置初始 level。category_weights、behavior_weights 为可选正数映射，同级别内按监督 token 选择，比例是目标值。普通回放由 SFT 的 general 任务提供。配置以 safety_training_manifest.json 和原检查点共同约束恢复。禁用分组预取。没有自动轮询、正式阈值、逐样本硬曝光上限或生产发布通道。

## 代码位置

- data/safety_cases.py、scripts/safety_data.py、nanochat/safety_protocol.py 管理合成题、视图、退回与身份校验。
- scripts/safety_train.py、scripts/safety_teacher.py 复用 stage_train、reward_train、kd_generate。nanochat/training_routes/encoding.py 显式附加调度信息，scripts/stage_train.py 将验证标志传到 RLVR 编码。
- eval/fixed_scoring.py 的诊断扩展与 eval/safety.py 的全文判分隔离。scripts/safety_eval.py 导出完整回答、盲审票、私有映射与比较。只把 safety_review.jsonl 给评审，复用 eval.faithfulness_review.summarize 汇总。
- scripts/safety_resume_check.py 是独立进程对比器，tests/test_safety_alignment.py 与 tests/test_safety_entry.py 覆盖工程契约。
