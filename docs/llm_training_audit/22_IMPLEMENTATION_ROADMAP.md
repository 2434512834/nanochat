# 复现、配置示例和下一步

在 Linux 仓库根目录使用已安装依赖的隔离解释器。运行示例中只有诊断使用 CPU 小模型。工作目录须为新路径，不把样例指向正式输出。后续预检使用真实数据，示例预算不能作为投产建议。

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_TRAIN_PYTHON="$(command -v python)" NANOCHAT_4060_PYTHON="$(command -v python)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NANOCHAT_RUN_SFT_TRAJECTORY=1
R="$(mktemp -d)"
bash runs/lifecycle_check.sh "$R/cpu"
python -m scripts.lifecycle_smoke "$R/cpu" --resume
M=runs/mid_coverage.example.json
B=runs/stage_budgets.example.json
bash runs/4060_full.sh --no-teacher --plan > "$R/4060.json"
bash runs/3090.sh --no-teacher --plan > "$R/3090.json"
bash runs/ampere.sh a100 --no-teacher --mid-budget "$M" --stage-budgets "$B" --plan > "$R/a100.json"
python -m scripts.formal_plan --depth 40 --mid-budget "$M" --output "$R/d40.json"
python -m scripts.launch_text a800 --no-teacher --mid-budget "$M" --stage-budgets "$B" --dry-run
python -m scripts.launch_text a800 --no-teacher --dpo "$R/cpu/dpotrain.jsonl" "$R/cpu/dpovalidation.jsonl" 1 --mid-budget "$M" --plan > "$R/dpo.json"
python - "$R" <<'PY'
import json,sys
from pathlib import Path
from scripts.training_cycle import validate
from scripts.training_cli import base_parser
from scripts.model_scale import estimate
root = Path(sys.argv[1])
for name in ("base", "sft", "joint", "agent", "native"):
    cfg = json.loads((root/"a100.json").read_bytes())
    stop = "base" if name == "native" else name
    modes = [s["mode"] for s in cfg["stages"]]
    cfg["stages"] = cfg["stages"][:modes.index(stop)+1]
    cfg.pop("self_improve", None)
    cfg["run_dir"] = str(root/("run-"+name))
    if stop == "base":
        cfg.pop("mid_training")
        cfg["stage_promotion"] = {"base": cfg["stage_promotion"]["base"]}
    base = cfg["stages"][1]
    if name == "native":
        base["args"] = [a for a in base["args"] if not a.startswith(("--attention=", "--dsa-", "--max-seq-len="))]
        base["args"].extend(["--attention=gqa-4", "--max-seq-len=8192",
                            '--position={"mode":"hprope","base":1000000,"partial_rotary_factor":0.5}'])
    validate(cfg)
    parsed = base_parser().parse_args(base["args"]+["--num-iterations="+str(base["steps"])])
    print(name, estimate(parsed, 32768)["params"])
    with (root/(name+".json")).open("x") as f:
        json.dump(cfg, f)
PY
```

|实例|用途与限制|
|---|---|
|1 cpu/spec.json|真实 D1 离线流程，诊断门槛，禁止用于发布|
|2 4060.json|4060 Ti 16GB 目标档 D2 实验，未实测本卡|
|3 3090.json|24GB 目标档 D6 实验，未实测本卡|
|4 a100.json|D32 候选，当前 BLOCKED|
|5 d40.json|3,353,395,306 参数估算，BASE 256000 步，67108864000 输入位。后训练必须重定标|
|6 base.json|从词表到纯 BASE|
|7 sft.json|BASE、Indexer、七段 MID 至 SFT|
|8 joint.json 与 agent.json|推理冷启动到联合 RLVR，再到项目环境|
|9 dpo.json|全计划插入真实 DPO 入口，路径仅供解析，需换成独立偏好数据|
|10 native.json|原生 8192、GQA-4、高基数部分旋转，估算 1,551,892,570 参数|
|11 sft.json 的 long 段|2048 → 4096，需足量真长文本，CPU 样例另测 64 → 128|
|12 a100.json 的完整 V2 路线|包含自我提升和严格策略，无教师。可用 --qwen4-teacher PACK 或 --distill TRAIN VALIDATION STEPS 替代 --no-teacher|

以上只生成计划或做小型验证。正式数据需先通过 --check 和隔离视图核对。--plan 展开配置，--dry-run 展开预算，--stage-data 准备视图，--run 会实际训练。本次未启动正式 --run。scripts.stage_pipeline 接受 V2 清单，原子阶段用 --source-dir、--source-step 和 --resume-step。恢复应使用原 run_dir 与原计划。调整阶段或数据需新目录。从已确认检查点单独启动应用对应阶段 CLI，未实现任意跳过上游并伪造晋级记录。

## 复现实验

```bash
python -m compileall -q scripts tests nanochat eval
python -m pytest -q --tb=short tests/test_{lifecycle_budget,lifecycle_review,training_cycle,cycle_gates,launch_text,mid_budget,launch_3090,prepare_exact_view,online_reward,stage_training,strict_run,strict_evaluation}.py
python -m pytest -q -s tests/test_{d32_preflight,base_four_step_resume}.py
python -m scripts.bench_update_probe --device cpu
python -m scripts.bench_update_probe --device cuda
CUDA_VISIBLE_DEVICES="" TORCH_COMPILE_DISABLE=1 python -m scripts.dsa_copy_probe --device cpu --steps 500 --curriculum fixed --policy both --seed 42
python -m pytest tests -q --tb=short -r f
```

仅在具有对应隔离环境的机器复现代码执行测试。若默认 FA3 缺依赖，单独用 NANOCHAT_ATTENTION_BACKEND=sdpa NANOCHAT_TRAIN_ATTENTION_BACKEND=sdpa 跑 tests/test_post_train.py，保留原失败。严格验证按 eval.strict_run pin、check、run 分 dev 和 final 两套，先锁定开发集选出的一个 ID，再执行一次 final。

## 下一轮优先级

1. P0 复现 D32 单变量容量和恢复。先单独改分块，再单独改 DSA 后端，检查每层选择分歧与标量更新，保持原阈值。
2. P0 在可隔离执行环境跑完整回归，冻结真实训练、开发和最终清单，补语义污染抽查。
3. P1 用 D4 → D6 → D8 → D12 的分阶段中文 BASE 曲线重估每窗口监督量，固定探针与种子，校准七段主源量和回放保持。
4. P1 同一权重测中文、复制、变长、组合、新实体与遗忘，匿名复核错误主体、结束和拒答。按任务家族留出而非仅换数值。
5. P1 按事实和步骤标注建立独立奖励验证，先取得真实非恒奖样本，再比较等生成预算的首答、搜索、纠错与多任务策略更新。
