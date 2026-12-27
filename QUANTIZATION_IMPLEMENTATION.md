# 运行与代码位置

WSL Linux，使用项目 Python 环境，从仓库根运行。以下 SRC 为已验证的本地微型原生 checkpoint 目录，示例步数 256。证据包内有 source。OUT 必须为新目录。使用项目的离线配置，未修改宿主网络。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
C=configs/quantization
mkdir "$OUT"
q(){ python -m scripts.quantize "$@" --device cuda; }
q inspect --config "$C/w4a16.yaml"
q calibrate --source "$SRC" --step 256 --config "$C/w4a16.yaml" --report "$OUT/cal.json"
q convert --source "$SRC" --step 256 --config "$C/w4a16.yaml" --output "$OUT/model" --report "$OUT/c.json"
python -m scripts.quant_verify --device cuda --artifact "$OUT/model" --conversion "$OUT/c.json" --report "$OUT/x.json"
q verify --artifact "$OUT/model" --expected "$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["manifest"])' "$OUT/c.json")"
q compare --artifact "$OUT/model" --source "$SRC" --step 256 --split final
q benchmark --artifact "$OUT/model" --batches 1 2 4 8 --lengths 128 512 1024 2048 4092 4096 8192 12288 --warmup 1 --repeats 2 --steps 4
q search --source "$SRC" --step 256 --candidates "$C"/{w8a16,w4a16,mixed_precision,int4_fused,int8_native}.yaml
q sensitivity --source "$SRC" --step 256 --config "$C/w4a16.yaml" --calibration "$C/calibration.jsonl"
```

原生 Python 加载入口为 nanochat.quantization.artifact.load，返回 model、tokenizer、config。缓存生成见 scripts.quantize.signature。CPU 选 int4_weight_only 或 int8_weight_only 与 --device cpu。CPT/KD 使用 --quant-config 集中绑定版本、精度和观察阶段，避免和 RLVR --group-size 重名。MX 训练沿用 --mx-qat，mx_fp4_qat.yaml 用于 FFN 打包。FP8 训练沿用项目算子。未新增分散的覆盖参数。训练与恢复示例见 QUANTIZATION_QAT_RESUME_REPORT.md。

新增 nanochat/quantization 下 __init__ 管策略和探针，codec 处理编码，linear 选层与替换，kernel 为 W4，ptq 为校准，qat 为训练状态，cache 为缓存，artifact 为持久化，validation 为评测、搜索和门禁。改动已有 scripts/stage_train.py、nanochat/gpt.py、attention_common.py、mx_quant.py，仅接入阶段设置/恢复、缓存 dtype、当前层读写和可选分块。scripts/quant_resume.py 和 quant_verify.py 提供独立进程验证。测试在 tests/test_quantization_native.py。

示例门禁读取证据包 metrics 下 before.json、after.json 和 thresholds.json，协议含来源、评测切分、批量、长度及生成参数。复用 eval.strict.read，未接入正式 promotion 和 strict_run。gate_inputs.py 说明如何从配对报告产生示例。返回码 2 表示拒绝。
```bash
q gate --before "$M/before.json" --after "$M/after.json" --thresholds "$M/thresholds.json"
```
