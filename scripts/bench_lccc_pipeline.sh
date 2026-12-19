#!/usr/bin/env bash
# From repository root, activate a WSL training environment before launching.
# SOURCE must contain the original LCCC-Base train and val Parquet directories.
set -e
export SOURCE=${SOURCE:-/mnt/d/data/nanochat/lccc_base}
export NANOCHAT_BASE_DIR=$(mktemp -d ~/lccc-perf.XXXXXXXX) WANDB_MODE=disabled OMP_NUM_THREADS=1
echo $NANOCHAT_BASE_DIR
python - <<'PY'
import os,json,pathlib,pyarrow.parquet as pq
from data.parquet.convert_to_parquet import convert_datasets
r=pathlib.Path(os.environ["NANOCHAT_BASE_DIR"])
p=pathlib.Path(os.environ["SOURCE"])
(r/"source").mkdir()
for split,n in [("train",2),("val",1)]:
 files=sorted((p/split).glob("*.parquet"))
 print(split,sum(pq.ParquetFile(f).metadata.num_rows for f in files))
 with (r/"source"/(split+".jsonl")).open("w") as out:
  for f in files[:n]:
   for b in pq.ParquetFile(f).iter_batches(columns=["text"]):
    for s in b.column(0).to_pylist():print(json.dumps(dict(text=s),ensure_ascii=False),file=out)
assert len(files) == 1, "Expected a single validation shard"
# Converter requires a nonempty third split. Reserve one unused train group.
with (r/"source/test.jsonl").open("w") as out:
 for s in pq.ParquetFile(sorted((p/"train").glob("*.parquet"))[2]).read_row_group(0,columns=["text"]).column(0).to_pylist():
  print(json.dumps(dict(text=s),ensure_ascii=False),file=out)
config={"datasets":[dict(name="lccc",path="source",row_group_size=1024,split_files={k:k+".jsonl" for k in ["train","val","test"]})]}
convert_datasets(config,r,r/"converted")
PY
python -m scripts.tok_train --dataset-path "$NANOCHAT_BASE_DIR/converted/lccc" --max-chars=3000000 --vocab-size=8192 > "$NANOCHAT_BASE_DIR/tok.log" 2>&1 || { tail -6 "$NANOCHAT_BASE_DIR/tok.log"; exit 1; }
python - <<'PY'
import time,pathlib,os
from nanochat.tokenizer import get_tokenizer
from data.parquet.token_cache import build_token_cache
r=pathlib.Path(os.environ["NANOCHAT_BASE_DIR"])
t=time.time()
build_token_cache(r/"converted/lccc",r/"cache",get_tokenizer())
elapsed=time.time()-t
print("cache",elapsed)
(r/"build_seconds.txt").write_text(str(elapsed))
PY
r=$NANOCHAT_BASE_DIR
function trial {
 export BENCH_STATS="$r/$1.json" TRANSFER=$2 MUON_STEPS=$3
 name=$1; n=$4; shift 4
 echo "$name"
 python -m scripts.bench_lccc_pipeline --device-type=cuda --attention-backend=sdpa --depth=4 --aspect-ratio=64 --head-dim=64 --attention=mha --window-pattern=L --max-seq-len=256 --device-batch-size=4 --total-batch-size=1024 --num-iterations=$n --timing-warmup-steps=50 --eval-every=1500 --eval-tokens=131072 --core-metric-every=-1 --sample-every=-1 --save-every=-1 --model-tag="$name" --dataset-path="${dataset:-$r/converted/lccc}" "$@" >"$r/$name.log" 2>&1 || { grep -E "Error|Exception" "$r/$name.log" | cut -c1-200; exit 1; }
 grep -E 'Run steady|Validation bpb' "$r/$name.log" | tail -2
}
mkdir "$r/full" "$r/code"
cp -r "$SOURCE"/{train,val} "$r/full/"
cp -r scripts nanochat data tasks eval pyproject.toml "$r/code/"
cd "$r/code"
trial fixedraw default 5 1500
trial fixedids default 5 1500 --token-cache-dir="$r/cache"
trial fixedthree default 3 1500 --token-cache-dir="$r/cache"
trial fixedahead prefetch 5 1500
trial fixedasync async 5 1500
trial fixedtext default 5 1500 --row-group-cache-mib=128
dataset="$r/full"
trial sustained default 5 6000
unset dataset
trial repeatids default 5 1500 --token-cache-dir="$r/cache"
trial repeatraw default 5 1500
python - <<'PY'
import os,time,random,statistics,json
from pathlib import Path
import pyarrow.parquet as pq
r=Path(os.environ["NANOCHAT_BASE_DIR"])
results={}
for path in [Path(os.environ["SOURCE"]),r/"converted/lccc"]:
 f=pq.ParquetFile(sorted((path/"train").glob("*.parquet"))[0])
 a=f.read_row_group(0,columns=["text"]).column(0)
 n=len(a)
 def shuffle():
  p=list(range(n))
  random.Random(42).shuffle(p)
 def bench(fn):
  times=[]
  for _ in range(7):
   t=time.perf_counter()
   for i in range(100):fn()
   times.append((time.perf_counter()-t)*1e4)
  return statistics.median(times)
 results[n]=dict(shuffle_us=bench(shuffle),arrow_us=bench(a.to_pylist))
print(results)
(r/"groups.json").write_text(json.dumps(results))
PY
python - <<'PY'
import torch,json,time,copy,os,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer,save_checkpoint,load_checkpoint
r=Path(os.environ["NANOCHAT_BASE_DIR"])
m,o,d,tok=load_checkpoint_with_tokenizer(r/"base_checkpoints/fixedraw",1500,"cpu",True)
with tempfile.TemporaryDirectory(dir=r) as tmp,ThreadPoolExecutor(1) as pool:
 start=time.perf_counter()
 obj=copy.deepcopy((m,o,d))
 snapshot=time.perf_counter()-start
 job=pool.submit(save_checkpoint,tmp,1500,*obj,tokenizer=tok)
 next(iter(m.values())).zero_()
 job.result()
 elapsed=time.perf_counter()-start
 a,b,c=load_checkpoint(tmp,1500,"cpu",True)
 torch.testing.assert_close(a,obj[0],rtol=0,atol=0)
 from torch.utils._pytree import tree_flatten
 leaves,tree=tree_flatten(b)
 expected,spec=tree_flatten(obj[1])
 assert tree==spec
 for x,y in zip(leaves,expected,strict=True):
  assert torch.equal(x,y) if torch.is_tensor(x) else x==y
 assert c["dataloader"]==d["dataloader"]
 result=dict(cpu_snapshot_s=snapshot,total_s=elapsed,model_optimizer_cursor_exact=True)
 print(result)
 (r/"snapshot.json").write_text(json.dumps(result))
PY
python - <<'PY'
import torch, json, time, os, statistics
from pathlib import Path
r=Path(os.environ["NANOCHAT_BASE_DIR"])
buffers=[torch.zeros(2048,dtype=torch.long,pin_memory=True),
         torch.zeros(4,257,dtype=torch.int32,pin_memory=True)[:,:256]]
dest=[torch.empty(t.shape,device="cuda",dtype=t.dtype) for t in buffers]
result={}
for asynchronous in (False,True):
 samples=[]
 for _ in range(8):
  start=time.perf_counter()
  for i in range(500):
   for x,y in zip(buffers,dest):
    y.copy_(x,non_blocking=asynchronous)
  torch.cuda.synchronize()
  samples.append((time.perf_counter()-start)*2000)
 result["async" if asynchronous else "blocking"]=statistics.median(samples[1:])
print(result)
(r/"h2d_us.json").write_text(json.dumps(result))
PY
python -m scripts.summarize_lccc_pipeline
