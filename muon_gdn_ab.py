"""Run in WSL with the nanochat Python environment. Writes muon_gdn_ab.csv."""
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
import itertools
train,val=data('train',150),data('valid',32)
src=inspect.getsource(inspect.unwrap(opt.muon_step_fused))
src=src[src.index('def muon_step_fused'):]
# Only change the block boundaries within Polar Express.
src=src.replace('    X = X /', '''    fused = X.shape[-2:] == (768,256)
    if fused:
        X = X.reshape(-1, rows, 256)
        if sample:
            errors.append(error(X))
    X = X /''').replace('if g.size(-2) > g.size(-1)', 'if X.size(-2) > X.size(-1)').replace('    g = X.to', '''    if fused:
        if sample:
            errors.append(error(X))
        X = X.reshape_as(g)
    g = X.to''').replace('    stacked_params.sub_', '''    if fused:
        updates.append((lr * g + lr * wd * stacked_params * mask).float().norm())
    stacked_params.sub_''')
def error(x):
    x=x.float()
    if x.size(-2)>x.size(-1): x=x.mT
    gram=x@x.mT
    return ((gram-torch.eye(x.size(-2),device=x.device)).square().sum((-1,-2))/x.size(-2)).sqrt().mean()
from torch import Tensor
_ns_steps_error = opt._ns_steps_error
polar_express_coeffs=opt.polar_express_coeffs
exec(src,globals())
opt.muon_step_fused=muon_step_fused
original=opt.MuonAdamW._compute_muon
def stamp():
    e=torch.cuda.Event(enable_timing=True)
    e.record()
    return e
def timed(*args):
    a=stamp()
    original(*args)
    events.append((a,stamp()))
opt.MuonAdamW._compute_muon=timed
def run(seed,rows):
    global sample,errors,updates,events
    torch.manual_seed(seed)
    m=GPT(GPTConfig(sequence_len=128,vocab_size=256,n_layer=4,n_head=4,n_kv_head=4,qsa_budget=16,n_embd=256,ffn_hidden_dim=704,ffn_activation='swiglu',compute_dtype='bfloat16')).cuda()
    m.init_weights()
    o=m.setup_optimizer()
    matched=[n for n,p in m.named_parameters() if tuple(p.shape)==(768,256)]
    assert len(matched)==3 and all(n.endswith('attn.qkv.weight') for n in matched),matched
    errors,updates,events,grads,ticks=[],[],[],[],[]
    for i,(x,y) in enumerate(train):
        sample=i in (29,79,129)
        ticks.append(stamp())
        o.zero_grad(set_to_none=True)
        loss=m(x,y)
        loss.backward()
        grads.append(torch.stack(torch._foreach_norm([p.grad for p in m.parameters() if p.grad is not None])).norm())
        o.step()
    end=stamp()
    end.synchronize()
    assert len(updates)==150 and len(errors)==6
    ms=ticks[30].elapsed_time(end)/120
    mu=sum(a.elapsed_time(b) for a,b in events[len(events)//5:])/120
    with torch.no_grad():
        m.eval()
        bpb=torch.stack([m(x,y) for x,y in val]).mean().item()/math.log(2)
    g=torch.stack(grads)
    row=[seed,rows,ms,mu,2048000/ms,bpb,g.median().item(),g.max().item(),(g>5*g.median()).sum().item(),torch.stack(updates).mean().item(),*torch.stack(errors).view(-1,2).mean(0).tolist()]
    assert all(map(math.isfinite,row))
    print(row)
    writer.writerow(row)
    f.flush()
with open('muon_gdn_ab.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('seed rows step_ms muon_ms tokens_s valid_bpb grad_med grad_max spikes update_norm err_before err_after'.split())
    for seed,order in enumerate(itertools.permutations([768,256,64]),42):
        for rows in order:
            run(seed,rows)
