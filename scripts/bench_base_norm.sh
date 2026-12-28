#!/usr/bin/env bash
# Run from repository root in the active Linux training environment.
# Supply a directory with LCCC train and validation shards, respectively.
set -e

src=${1:?provide the LCCC shard directory}
export NANOCHAT_BASE_DIR=$(mktemp -d ~/norm-ab.XXXXXXXX) WANDB_MODE=disabled OMP_NUM_THREADS=1
echo "$NANOCHAT_BASE_DIR"
python -c 'import runpy,os,pathlib;runpy.run_path("tests/test_base_signal_resume.py")["_make_tokenizer"](pathlib.Path(os.environ["NANOCHAT_BASE_DIR"])/"tokenizer")'
git show 15b171c99051aa6316910e899c2899565e26728e:nanochat/optim.py > "$NANOCHAT_BASE_DIR/oldopt.py"
mkdir -p "$NANOCHAT_BASE_DIR/data/"{train,val}
cp "$src/shard_00000.parquet" "$NANOCHAT_BASE_DIR/data/train/"
cp "$src/shard_06542.parquet" "$NANOCHAT_BASE_DIR/data/val/"
export PYTHONPATH="$NANOCHAT_BASE_DIR${PYTHONPATH:+:$PYTHONPATH}"
sha256sum "$NANOCHAT_BASE_DIR"/data/*/*.parquet
python - <<'PY'
import torch as t,oldopt
from nanochat.optim import MuonAdamW
from types import SimpleNamespace
t.manual_seed(42)
params=[t.nn.Parameter(t.zeros(256,256,device="cuda")) for _ in range(24)]
opt=SimpleNamespace(param_groups=[dict(kind="adamw",params=params)],max_grad_norm=None)
infos=[dict(param_infos={p:dict(grad_slice=t.randn_like(p),is_small=True) for p in params})]
for cls in (oldopt.MuonAdamW,MuonAdamW):
 def run():
  return cls._check_and_clip_reduced_gradients(opt,infos,0,1)
 for _ in range(20):run()
 a,b=[t.cuda.Event(enable_timing=True) for _ in range(2)]
 a.record()
 for _ in range(200):result=run()
 b.record()
 b.synchronize()
 with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
  run()
  t.cuda.synchronize()
 launches=sum(1 for e in prof.events() if "LaunchKernel" in e.name)
 print(cls.__module__,result,"ms",a.elapsed_time(b)/200,"launches",launches)
PY
for mode in old new new old; do
 log=$NANOCHAT_BASE_DIR/$mode-$RANDOM.log
 MODE=$mode python -c '
import os,runpy,oldopt,nanochat.optim
if os.environ["MODE"]=="old":
 nanochat.optim.MuonAdamW._check_and_clip_reduced_gradients=oldopt.MuonAdamW._check_and_clip_reduced_gradients
runpy.run_module("scripts.base_train",run_name="__main__")
' --device-type=cuda --attention-backend="${NANOCHAT_TRAIN_ATTENTION_BACKEND:-fa2}" --depth=4 --aspect-ratio=64 --head-dim=64 --attention=mha --window-pattern=L --max-seq-len=256 --device-batch-size=4 --total-batch-size=1024 --num-iterations=130 --timing-warmup-steps=30 --eval-every=130 --eval-tokens=1024 --core-metric-every=-1 --sample-every=-1 --save-every=-1 --model-tag="$mode-$RANDOM" --dataset-path="$NANOCHAT_BASE_DIR/data" > "$log" 2>&1 || { grep -iE "error|exception" "$log" | tail -4; exit 1; }
 echo $mode; grep -E "Run steady|Validation bpb|checkpoint_save" "$log" | tail -4
done
