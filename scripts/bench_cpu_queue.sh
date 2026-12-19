#!/usr/bin/env bash
# From repo root in the training venv, pass the directory prepared by bench_lccc_pipeline.sh.
set -eu
src=$(realpath "${1:?Pass LCCC experiment directory}")
r=$(mktemp -d ~/lccc-queue.XXXXXXXX)
echo "$r"
export NANOCHAT_BASE_DIR="$r" WANDB_MODE=disabled OMP_NUM_THREADS=1
cp -r "$src/tokenizer" "$r/"
i=0
function trial {
 export BENCH_STATS="$r/$1.json" QUEUE_DEPTH=$2
 name=$1; n=1000; shift 2
 echo "$name"
 python -m scripts.bench_cpu_queue --no-prefetch --device-type=cuda --attention-backend=sdpa --depth=4 --aspect-ratio=64 --head-dim=64 --attention=mha --window-pattern=L --max-seq-len=256 --device-batch-size=4 --total-batch-size=1024 --num-iterations=$n --timing-warmup-steps=50 --eval-every=1000 --eval-final-only --eval-tokens=32768 --core-metric-every=-1 --sample-every=-1 --save-every=-1 --model-tag="$name" --dataset-path="$src/converted/lccc" "$@" >"$r/$name.log" 2>&1 || { grep -E "Error|Exception" "$r/$name.log" | cut -c1-200; exit 1; }
 grep -E 'Run steady|Validation bpb' "$r/$name.log" | tail -2
}

for spec in q8:8 raw:0 async:-1 q64:64 q64:64 async:-1 raw:0 q8:8; do
 key=${spec%:*}
 i=$((i+1))
 flags=()
 trial "fifo${i}_$key" "${spec#*:}" "${flags[@]}"
done
python - <<'PY'
import os, json, re, statistics as st
from pathlib import Path
import torch
from nanochat.checkpoint_manager import load_checkpoint
r=Path(os.environ["NANOCHAT_BASE_DIR"])
out={}
for key in ("raw","async","q8","q64"):
 rows=[]
 for f in sorted(r.glob(f"fifo*_{key}.json"),key=lambda p:int(p.name[4:].split("_")[0])):
  d=json.loads(f.read_text())
  log=f.with_suffix(".log").read_text()
  a=d.pop("fetch_ms")[51:]
  assert len(a)==950
  m,_,meta=load_checkpoint(r/"base_checkpoints"/f.stem,1000,"cpu")
  state=meta["dataloader"]["states"][0]
  if not out and not rows:
   ref=m
   refstate=state
  d.update(run=f.stem,tok_s=int(re.search(r"Run steady-state throughput: ([0-9,]+)",log)[1].replace(",","")),fetch_mean_ms=st.mean(a),fetch_p99_ms=st.quantiles(a,n=100)[98],pss_mib=sum(d["memory"][-1]),worker_mib=d["memory"][-1][1],bpb=float(re.findall(r"Validation bpb: ([0-9.]+)",log)[-1]),weights_equal=m.keys()==ref.keys() and all(torch.equal(m[k],ref[k]) for k in ref),same_cursor=state["cursor"]==refstate["cursor"])
  rows.append(d)
 assert len(rows)==2
 out[key]=rows
 print(key,*[round(st.mean(x[k] for x in rows),3) for k in ["tok_s","fetch_mean_ms","fetch_p99_ms","first_s","pss_mib","worker_mib","payload_bytes"]], all(x["weights_equal"] and x["same_cursor"] for x in rows))
(r/"queue_results.json").write_text(json.dumps(out,indent=2)+"\n")
PY
