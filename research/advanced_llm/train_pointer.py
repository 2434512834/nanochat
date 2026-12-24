"""Train only the causal A1 output head. Checkpoints always refer to a fixed parent."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from advanced_llm import causal_pointer as pointer
from advanced_llm.checkpoint import read, record, restore, save, source_id
from advanced_llm.config import unique, validate
from advanced_llm.data import prepare
from advanced_llm.experiment import environment
from advanced_llm.model import build
from nanochat.tokenizer import RustBPETokenizer
from . import binding_data as data
from . import copy_curriculum as cur
from . import prompt_copy as pc
from .paired_recall import digest,require

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2] / "outputs/advanced_llm_v1"
PARENT = "ebfb7ee21b58f2add26de0c67c32a695455f5e1c9e9e4b51e93c2d5a2cf34953"
ARCHIVE = "e5cdb0e23fd7251c9cdf9384edbf72c8a88798b2c7d9b53a6134a1fa5aa0006f"


@dataclass(frozen=True)
class Schedule:
    steps: int = 2048
    pairs: int = 12
    long_interval: int = 32
    lr: float = 0.003
    retention: float = 0.35

    def __post_init__(self):
        for n in (self.steps,self.pairs,self.long_interval):
            require(type(n) is int and n>0,"Expected positive integer schedule")
        require(self.steps%(2*self.long_interval)==0,"Use two equal phases containing long batches")
        for rate in (self.lr,self.retention):
            require(type(rate) in (int,float) and math.isfinite(rate) and 0<rate<=1,"Invalid rate")


def single_gpu():
    require(int(os.environ.get("WORLD_SIZE",1))==1 and "RANK" not in os.environ
            and "LOCAL_RANK" not in os.environ and not torch.distributed.is_initialized()
            and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"Single BF16 GPU required")
    return torch.device("cuda")


def sources():
    return {p.name:digest(p.read_bytes()) for p in (
        HERE, Path(pointer.__file__),Path(data.__file__),Path(pc.__file__),Path(cur.__file__)
    )}


def parent(root,device):
    blob = (HERE.parent/"benchmarks/A1_copy_curriculum.json").read_bytes()
    require(digest(blob)==ARCHIVE,"Changed curriculum archive")
    report = json.loads(blob,object_pairs_hook=unique)
    state,stamp = read(root/"curriculum_024/step-003072.json")
    reference = pc.reference()["identity"]
    recipe = cur.schedule()
    require(stamp==PARENT==report["saves"][-1] and state["cursor"]==cur.TOTAL
            and json.loads(json.dumps(state["identity"])) == report["identity"]
            and source_id(recipe)==reference["source_code"],"Wrong A1 source or parent")
    raw = (root/"A1_12k/tokenizer.json").read_bytes()
    require(digest(raw)==reference["sources"]["tokenizer"],"Tokenizer changed")
    tok = RustBPETokenizer.from_snapshot_bytes(raw,expected_vocab_size=recipe.model.vocab)
    model = build(recipe,device)
    model.load_state_dict(state["model"],strict=True)
    return model.eval().requires_grad_(False),tok


def corpus(path):
    orig = pc.reference()["identity"]
    _,train,val,info = prepare(path,validate(orig["config"]))
    require(info==orig["sources"],"Data, split or tokenizer changed")
    return train[0].flatten(),val


def identity(schedule,cfg,device):
    ref = pc.reference()["identity"]
    return dict(schedule=asdict(schedule),head=asdict(cfg),parent=PARENT,seed=data.SEED,
                inputs=ref["sources"],base_code=ref["source_code"],sources=sources(),
                environment=environment(device))


def init_head(tok,cfg,device):
    return pointer.CausalPointer(tok.get_vocab_size(),tok.encode_special("<|assistant_end|>"),cfg).to(device)


def decoder(base,tok,path):
    state,stamp = read(path)
    meta = state["identity"]
    cfg = pointer.PointerConfig(**meta["head"])
    plan = Schedule(**meta["schedule"])
    device = base.get_device()
    require(meta==identity(plan,cfg,torch.device(device.type)) and state["cursor"]==plan.steps,
            "Expected matching final head")
    head = init_head(tok,cfg,device)
    head.load_state_dict(state["model"],strict=True)
    return pointer.PointerDecoder(base,head.requires_grad_(False)),stamp


def controls(tokens,tok):
    # Regularize the generator route on both continuous text and assistant prefixes.
    rows = tokens[:(len(tokens)//32)*32].reshape(-1,32).clone()
    rows[::2,25] = tok.encode_special("<|user_end|>")
    rows[::2,26] = tok.encode_special("<|assistant_start|>")
    return rows


def update(base,head,opt,batch,control,plan):
    x,pos,y = batch
    with torch.no_grad():
        hidden = base(x,logits_mode="hidden")
        base_logits = base._project_logits(hidden.gather(1,pos[...,None].expand(-1,-1,hidden.size(-1))))
    opt.zero_grad(set_to_none=True)
    logs = head(x,pos,base_logits)
    nll = F.nll_loss(logs.flatten(0,1),y.flatten())
    route = head.encode(control)[2]
    keep = -route.log_softmax(-1)[...,0].mean()
    loss = nll+plan.retention*keep
    loss.backward()
    weights = list(head.parameters())
    require(all(p.grad is not None for p in weights),"Disconnected gradient")
    norm = torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
    before = [p.detach().clone() for p in weights]
    opt.step()
    with torch.no_grad():
        delta = torch.stack([(p-v).norm() for p,v in zip(weights,before,strict=True)])
        moments = [opt.state[p][k] for p in weights for k in ("exp_avg","exp_avg_sq")]
        valid = torch.stack([v.isfinite().all() for v in moments]).all()
        stats = torch.stack([nll,keep,norm,delta.norm(),delta.gt(0).sum(),valid]).tolist()
    require(all(math.isfinite(x) for x in stats) and min(stats[2:])>0,"Invalid gradient, update or state")
    return stats[:-1]


def replay_match(left,right):
    if isinstance(left,torch.Tensor):
        return isinstance(right,torch.Tensor) and torch.equal(left,right)
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(replay_match(v,right[k]) for k,v in left.items())
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(replay_match(a,b) for a,b in zip(left,right,strict=True))
    return left==right


def fit(root,dataset,out,plan=Schedule(),cfg=pointer.PointerConfig(),resume=None):
    device = single_gpu()
    base,tok = parent(root,device)
    tokens,_ = corpus(dataset)
    general = controls(tokens,tok).to(device)
    torch.manual_seed(data.SEED)
    head = init_head(tok,cfg,device)
    opt = torch.optim.AdamW(head.parameters(),lr=plan.lr,betas=(.9,.97),fused=True)
    meta = identity(plan,cfg,device)
    trace = restore(resume,head,opt,meta) if resume else []
    mid = plan.steps//2
    require(not resume or len(trace)==mid,"Resume from midpoint only")
    out.mkdir(parents=True,exist_ok=False)
    record(out/"identity.json",meta)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    snapshots = []
    for i in range(len(trace),plan.steps):
        long = (i+1)%plan.long_interval==0
        rows = list(data.examples(tok,i,1 if long else plan.pairs,long))
        batch = data.assemble(tok,rows,long)
        ctrl = (torch.arange(16,device=device)+i*16)%len(general)
        stats = update(base,head,opt,tuple(v.to(device) for v in batch),general.index_select(0,ctrl),plan)
        trace.append([i+1,len(rows),batch[0].numel(),pc.hash_rows(rows),*stats])
        if (i+1)%256==0:
            print(i+1,stats,flush=True)
        if i+1 in (mid,plan.steps):
            path,sha = save(out,head,opt,meta,trace)
            check,stamp = read(path)
            require(stamp==sha and check["identity"]==meta and check["steps"]==trace
                    and replay_match(head.state_dict(),check["model"])
                    and all(int(s["step"])==i+1 for s in opt.state.values()),"Reload drift")
            snapshots.append(sha)
    record(out/"training.json",dict(identity=meta,saves=snapshots,trace=trace,
           resumed_from=read(resume)[1] if resume else None,wall=time.perf_counter()-start,
           peak=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in head.parameters())))
    return path


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--config",type=Path,help="JSON object with schedule and head fields")
    args=parser.parse_args()
    options = json.loads(args.config.read_bytes(),object_pairs_hook=unique) if args.config else {}
    require(isinstance(options,dict) and set(options)<={"schedule","head"},"Unknown settings")
    print(fit(args.root,args.dataset,args.out, Schedule(**options.get("schedule",{})),
              pointer.PointerConfig(**options.get("head",{})),args.resume))
