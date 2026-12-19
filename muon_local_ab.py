"""Run in WSL with the nanochat Python environment. Writes muon_local_ab.csv."""
import inspect, json, math, csv, os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["NANOCHAT_TRAIN_ATTENTION_BACKEND"] = "sdpa"
os.environ["NANOCHAT_ATTENTION_BACKEND"] = "sdpa"
from pathlib import Path
import torch
import nanochat.optim as opt
from nanochat.gpt import GPT,GPTConfig
def data(split,n):
    with next(Path('/mnt/d/LLM数据集/LCCC-base-split').glob('*_'+split+'.json')).open() as f:
        s=f.read(2000000).strip()[1:].lstrip()
    b=bytearray()
    while len(b)<n*2048+1:
        row,k=json.JSONDecoder().raw_decode(s)
        b.extend(('\n'.join(row)+'\n').encode())
        s=s[k:].lstrip(' \n,\t\r')
    t=torch.tensor(b[:n*2048+1],device='cuda',dtype=torch.long)
    return list(zip(t[:-1].view(n,16,128),t[1:].view(n,16,128)))
train,val=data('train',150),data('valid',16)
src=inspect.getsource(inspect.unwrap(opt.muon_step_fused))
src=src[src.index('def muon_step_fused'):]
assert '* 1.01' in src
original=opt.MuonAdamW._compute_muon
def timed(*args):
    a=torch.cuda.Event(enable_timing=True)
    z=torch.cuda.Event(enable_timing=True)
    a.record()
    original(*args)
    z.record()
    events.append((a,z))
opt.MuonAdamW._compute_muon=timed
def run(seed,steps,factor):
    torch.manual_seed(seed)
    m=GPT(GPTConfig(sequence_len=128,vocab_size=256,n_layer=4,n_head=4,n_kv_head=2,n_embd=256,ffn_hidden_dim=704,ffn_activation='swiglu',compute_dtype='bfloat16')).cuda()
    m.init_weights()
    o=m.setup_optimizer()
    for g in o.param_groups:
        if g['kind']=='muon':g['ns_steps']=steps
    exec(src.replace('* 1.01','* '+str(factor)),vars(opt))
    events.clear()
    ticks=[]
    for x,y in train:
        ticks.append(torch.cuda.Event(enable_timing=True))
        ticks[-1].record()
        o.zero_grad(set_to_none=True)
        loss=m(x,y)
        loss.backward()
        o.step()
    end=torch.cuda.Event(enable_timing=True)
    end.record()
    end.synchronize()
    ms=ticks[30].elapsed_time(end)/120
    mu=sum(a.elapsed_time(b) for a,b in events[len(events)//5:])/120
    with torch.no_grad():
        m.eval()
        bpb=torch.stack([m(x,y) for x,y in val]).mean().item()/math.log(2)
    row=[seed,steps,factor,ms,mu,2048000/ms,bpb]
    print(row)
    writer.writerow(row)
    f.flush()
events=[]
with open('muon_local_ab.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('seed steps factor step_ms muon_ms bytes_s valid_bpb'.split())
    arms=[(5,1.01),(3,1.01),(5,1.02)]
    for i in range(3):
        for a in arms[i:]+arms[:i]: run(42+i,*a)
    try:
        run(42,8,1.01)
    except ValueError as exc:
        if "ns_steps" not in str(exc):
            raise
        print("Expected rejection:", exc)
    else:
        raise AssertionError("Unsupported ns_steps=8 was silently accepted")
