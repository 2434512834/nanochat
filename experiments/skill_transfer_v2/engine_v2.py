"""One shared nanochat decoder with a full 13K head. No target task IDs in prompts."""
import hashlib,json,random,re,time,os
from pathlib import Path
from functools import lru_cache
from collections import Counter
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from nanochat.gpt import GPT,GPTConfig
from nanochat.tokenizer import RustBPETokenizer

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,obj):
    tmp=p.with_suffix(".partial")
    if p.suffix==".pt":torch.save(obj,tmp)
    else:tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    os.replace(tmp,p)

def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]

def flags(name):
    code=name[0:2]
    return dict(split=code in ("A1","A3","A5","A6","A7") or name.startswith("X"),
                pos=code in ("A2","A3","A5","A6","A7") or name in ("Xpos","Xfixed","Xdigit"),
                boundary=code in ("A2","A3","A5","A6","A7") or name in ("Xbound","Xfixed","Xdigit"),
                worked=code in ("A4","A5","A6","A7") or name.startswith("X"),
                paired=code in ("A6","A7") or name.startswith("X"),
                curriculum=code=="A7",replay=code=="A7" and "noreplay" not in name,
                offset=name!="Xfixed",digit=name=="Xdigit",segment=name=="Xsegment")

class Codec:
    def __init__(self,root):
        meta=json.loads((root/"tokenizer/training_manifest.json").read_text())
        self.identity=digest(root/"tokenizer/tokenizer.json")
        self.tok=RustBPETokenizer.from_directory(root/"tokenizer")
        assert self.identity==meta["tokenizer_snapshot_sha256"]
        assert self.tok.get_vocab_size()==json.loads((root/'d32_formal.json').read_text())["vocab_size"]==13000
        self.bos=self.tok.get_bos_token_id()
        self.sep,self.eos=[self.tok.encode_special(k) for k in ("<|assistant_start|>","<|assistant_end|>")]
        texts=[self.tok.decode([i]) for i in range(13000)]
        self.ascii=torch.tensor([bool(re.fullmatch("[A-Za-z0-9]+",s)) for s in texts],device='cuda')
        self.numeric={i for i,s in enumerate(texts) if re.fullmatch("[0-9]",s)}

    @lru_cache(maxsize=180000)
    def encode(self,s,split):
        z=[i for part in re.split('([A-Za-z0-9])',s) if part for i in self.tok.encode(part)] if split else self.tok.encode(s)
        if self.tok.decode(z)!=s or {self.sep,self.eos,self.bos}.intersection(z):
            raise ValueError("invalid content")
        return z

    def prompt(self,q,f):
        return [self.bos,*self.encode(q,f["split"]),self.sep]

    def places(self,p):
        # Only prefill tokens in p, never the reference output.
        v=[0]*len(p)
        for i in reversed(range(len(p)-1)):
            if p[i] in self.numeric:v[i]=v[i+1]+1
        return v

def model_for(codec,f,seed,device="cuda"):
    torch.manual_seed(seed)
    cfg=GPTConfig(sequence_len=8448,n_layer=3,n_head=4,n_kv_head=4,n_embd=128,vocab_size=13000,
                  text_profile="plain",ffn_activation="swiglu",compute_dtype="bfloat16",embedding_precision="C")
    model=GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device,"sdpa")
    model.fused_softcap_ce=False
    gen=torch.Generator(device='cpu').manual_seed(1162)
    bank=(torch.randn(384,128,generator=gen)*.8).to(device)
    model.shift=0
    model.places=None
    def hook(mod,args,x):
        ids=args[0]
        idx=torch.arange(ids.size(1),device=device)[None,:]
        at=torch.where(ids==codec.sep,idx,-1).cummax(1).values
        inside=codec.ascii[ids]
        prev=torch.nn.functional.pad(inside[:,:-1],(1,0))
        pos=idx-torch.where(prev,-1,idx).cummax(1).values+1
        slot=torch.where(at>=0,idx-at+1,torch.where(inside|prev,pos,0)).clamp_max(290)
        plus=torch.zeros_like(x)
        if f["pos"]:plus=plus+bank[slot+model.shift]*(slot!=0).unsqueeze(-1)
        if f["boundary"]:plus=plus+bank[-1]*(prev&~inside&(at<0)).unsqueeze(-1)
        if f["digit"]:
            v=model.places[:,:ids.shape[1]]
            plus=plus+bank[300+v.clamp_max(64)]*(v!=0).unsqueeze(-1)
        if f["segment"]:plus=plus+bank[-2]*(inside&(at<0)).unsqueeze(-1)
        return x+plus.to(x.dtype)
    if any(f[k] for k in ("pos","boundary","digit","segment")):model.transformer.wte.register_forward_hook(hook)
    return model

def target(r,f):
    if f["worked"] and 'trace' in r:return r["trace"]
    return r.get("paired_a",r["a"]) if f["paired"] else r["a"]

def training_arrays(data,codec,f,width=128):
    xs=[]; ys=[]; places=[]; stages=[]; tasks=[]
    for r in data:
        if r.get('primitive') and not f['worked']:continue
        q=r.get("paired_q",r["q"]) if f['paired'] else r['q']
        p=codec.prompt(q,f)
        a=codec.encode(target(r,f),f["split"])+[codec.eos]
        gap=width+1-len(p)-len(a)
        if gap<0:raise ValueError((width,len(p),len(a),q))
        xs.append(p+a[:-1]+[0]*gap)
        ys.append([-1]*(len(p)-1)+a+[-1]*gap)
        places.append(codec.places(p)+[0]*(width-len(p)))
        stages.append(r["level"]);tasks.append(r["t"])
    return torch.tensor(xs),torch.tensor(ys),torch.tensor(places),torch.tensor(stages),torch.tensor(tasks)

def schedule(stages,f,steps,batch,seed):
    g=torch.Generator().manual_seed(945+seed)
    def pick(pool,count):
        assert len(pool)
        return pool[torch.randint(len(pool),(count,),generator=g)]
    pool=torch.arange(len(stages))
    if not f["curriculum"]:return pick(pool,steps*batch).view(steps,batch)
    blocks=[]
    for lev in range(4):
        n=steps*(lev+1)//4-steps*lev//4
        k=(batch//3 if lev else 0) if f["replay"] else 0
        cur=pick(pool[stages==lev],n*(batch-k)).view(n,-1)
        if k:cur=torch.cat([cur,pick(pool[stages<lev],n*k).view(n,k)],1)
        blocks.append(cur)
    return torch.cat(blocks)

def packed(schedule,ys):
    # Select exactly the supervised states, no truncation and no target-length hints at decoding.
    counts=(ys!=-1).sum(1)[schedule].sum(1)
    cap=int(counts.max())
    positions=[]
    for part in schedule.split(128):
        mask=(ys[part].flatten(1)!=-1)
        r,c=mask.nonzero(as_tuple=True)
        order=torch.arange(len(r))-(mask.sum(1).cumsum(0)-mask.sum(1))[r]
        chosen=torch.zeros((len(part),cap),dtype=torch.long)
        chosen[r,order]=c
        assert torch.equal(mask.gather(1,chosen).sum(1),mask.sum(1))
        positions.append(chosen)
    return torch.cat(positions),counts

def train(folder,codec,data,identity,steps,seed,name,batch=24,width=128,stop=None,init=None):
    f=flags(name)
    folder.mkdir(parents=True,exist_ok=True)
    meta=dict(identity=identity,tokenizer=codec.identity,steps=steps,seed=seed,name=name,batch=batch,width=width,flags=f,
              init=digest(init) if init else None,torch=str(torch.__version__),device=torch.cuda.get_device_name())
    manifest=folder/"plan.json"
    if manifest.exists() and json.loads(manifest.read_text())!=meta:raise ValueError("resume identity mismatch")
    save(manifest,meta)
    if (folder/"done.json").exists():
        if digest(folder/"model.pt")!=json.loads((folder/"done.json").read_text())["sha256"]:raise ValueError("checkpoint checksum mismatch")
        return
    start=time.monotonic()
    x,y,place,levels,tasks=training_arrays(data,codec,f,width)
    sch=schedule(levels,f,steps,batch,seed)
    packed_idx,counts=packed(sch,y)
    shifts=torch.randint(0,64,(steps,batch,1),generator=torch.Generator().manual_seed(seed+33))
    torch.cuda.reset_peak_memory_stats()
    model=model_for(codec,f,seed)
    if init:model.load_state_dict(torch.load(init,weights_only=True,map_location='cuda'))
    initial=model.lm_head.weight.detach().clone()
    opt=mixed_optimizer(model, lr=.002, weight_decay=.01, betas=(.9,.98))
    history=[]
    begin=0
    for candidate in sorted(folder.glob("resume-*.pt"),reverse=True):
        checksum=candidate.with_suffix(".json")
        if not checksum.exists() or digest(candidate)!=json.loads(checksum.read_text())["sha256"]:continue
        z=torch.load(candidate,map_location='cuda',weights_only=True)
        if z["plan"]!=meta:raise ValueError("foreign state")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["opt"])
        history=z["trace"];begin=z["step"]
        del z
        break
    if not begin and list(folder.glob("resume-*.pt")):raise ValueError("no intact resume state")
    X,Y,P,S,I,H=[v.cuda() for v in (x,y,place,sch,packed_idx,shifts)]
    ids=S[0].clone();pos=I[0].clone();shift=H[0].clone()
    if f['offset']:model.shift=shift
    def step():
        opt.zero_grad(set_to_none=True)
        if f["digit"]:model.places=P[ids]
        h=model(X[ids],logits_mode="hidden").flatten(0,1)
        loss=model._training_loss(h.index_select(0,pos),Y[ids].flatten()[pos],"mean")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        return torch.stack([loss.detach(),norm])
    cut=min(steps,stop or steps)
    if begin>cut:raise ValueError("resume beyond requested stop")
    stream=torch.cuda.Stream()
    result=torch.empty((steps,2),device='cuda')
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(begin,cut):
            ids.copy_(S[j]);pos.copy_(I[j]);shift.copy_(H[j])
            if j==begin+5:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    output=step()
            if j<begin+5:result[j].copy_(step())
            else:
                graph.replay()
                result[j].copy_(output)
            n=j+1
            if n in {steps//4,steps//2,3*steps//4,cut}:
                stream.synchronize()
                chunk=result[len(history):n]
                if not torch.isfinite(chunk).all():raise ValueError("nonfinite")
                history.extend(chunk.tolist())
                assert int(next(iter(opt.state.values()))["step"].item())==n
                if n==steps:continue
                path=folder/f"resume-{n:06}.pt"
                save(path,dict(plan=meta,step=n,model=model.state_dict(),opt=opt.state_dict(),trace=history))
                save(path.with_suffix('.json'),dict(sha256=digest(path),tokens=int(counts[:n].sum())))
                print(folder.name,n,history[-1],round(time.monotonic()-start,2),flush=True)
    torch.cuda.synchronize()
    if cut<steps:return
    delta=float((model.lm_head.weight-initial).norm())
    assert delta>0 and len(history)==steps
    save(folder/'model.pt',model.state_dict())
    save(folder/'trace.json',history)
    save(folder/'done.json',dict(sha256=digest(folder/'model.pt'),supervised=int(counts.sum()),
              delta=delta,rows=len(x),seen=sch.unique().numel(),seconds=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated()/2**20,params=sum(p.numel() for p in model.parameters()),
              last_loss=sum(l[0] for l in history[-20:])/min(steps,20),steps=steps,
              task_counts=Counter(tasks[sch].flatten().tolist()),resumed=begin))
    print("done",folder,round(time.monotonic()-start,1),flush=True)
