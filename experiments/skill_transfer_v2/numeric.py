import json,sys,traceback
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from scripts.validation.model_inference import run
from scripts.ampere_numeric import measure
from engine_v2 import save,digest

root=Path(sys.argv[1])
folder=root/sys.argv[2]
folder.mkdir()
import nanochat
save(folder/"env.json",dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),source=nanochat.__file__,
       sha={p.name:digest(p) for p in [Path(nanochat.__file__).parent/q for q in ('optim.py','gpt.py','engine.py')]}))
fail=[]
for backend in (() if 'dsa-only' in sys.argv else ('default','math')):
    for dtype in ("bf16","fp32"):
        for seed in (42,73,127,211):
            key=f"{backend}-{dtype}-{seed}"
            try:
                with (nullcontext() if backend=="default" else sdpa_kernel(SDPBackend.MATH)):
                    result=run(SimpleNamespace(seed=seed,dtype=dtype,device="cuda"))
            except Exception:
                result=dict(status="ERROR",reason=traceback.format_exc())
            save(folder/(key+'.json'),result)
            print(key,result["status"],result.get("reason","")[-260:])
            if result['status']!='PASS':fail.append(key)
a=SimpleNamespace(gpu="4060",case="dsa-full",backbone="dsa",backend="sdpa",depth=4,batch=2,length=256,tokens=512,
                  deterministic=True,warmup=5,prefetch=False,muon_chunk=None,tokenizer=root/"tokenizer",
                  data=root/"lccc" if (root/"lccc").exists() else Path("/mnt/d/data/nanochat/lccc_base"))
torch.use_deterministic_algorithms(True)
measure(a,folder)
print("failed",fail)
sys.exit(bool(fail))
