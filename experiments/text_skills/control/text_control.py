"""Experimental response adapter for pinned native nanochat. Does not edit its checkpoint."""
import argparse, json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import torch
from torch import nn
import torch.nn.functional as F
from nanochat.training_routes.admission import parse_training_row
from nanochat.checkpoint_manager import build_model, tokenizer_sha256
from nanochat.context_policy import resolve_context_policy

MOVES=('直接回答','先澄清','先规划','核对','修订','使用工具')
STATES=('信息足够','存在缺口','材料冲突','草稿有误','需要核验')
TONES=('中性','温和','正式')
SCHEMA={'version':1,'moves':MOVES,'states':STATES,'tones':TONES,'levels':4}


class Control(nn.Module):
    """Two small predictions read the final prompt state. Controls affect token logits."""
    def __init__(self,d,r):
        super().__init__()
        if type(r) is not int or not 1<=r<=d: raise ValueError('rank must be in 1..d')
        self.down=nn.Linear(d,r,bias=False)
        self.up=nn.Linear(r,d,bias=False)
        nn.init.zeros_(self.up.weight)
        self.level=nn.Embedding(4,r)
        self.tone=nn.Embedding(len(TONES),r)
        nn.init.normal_(self.level.weight,std=.1)
        nn.init.normal_(self.tone.weight,std=.1)
        self.move=nn.Linear(d,len(MOVES))
        self.state=nn.Linear(d,len(STATES))

    def change(self,h,level,tone):
        if type(level) is not int or level not in range(4) or tone not in TONES:
            raise ValueError("Expected integer level 0..3 and known tone")
        c=self.level.weight[level]+self.tone.weight[TONES.index(tone)]
        return h.float()+self.up(F.silu(self.down(h.float())+c))

    def inspect(self,prompt_end):
        return self.move(prompt_end.float()),self.state(prompt_end.float())


def encode(tok,row,limit):
    prompt=row['prompt']
    if not isinstance(prompt,str) or not prompt.strip() or not isinstance(row['answer'],str) or not row['answer'].strip():
        raise ValueError("empty prompt or answer")
    if type(row['level']) is not int or row['level'] not in range(4) or row['tone'] not in TONES:
        raise ValueError("invalid level or tone")
    conv={'messages':[{'role':'user','content':prompt},{'role':'assistant','content':row['answer']}]}
    seq,mask=tok.render_conversation(conv)
    pre=tok.render_for_completion(conv)
    n=len(pre)
    if seq[:n]!=pre or any(mask[:n]) or not all(mask[n:]) or len(seq)-1>limit or len(seq)<=n+1:
        raise ValueError('prompt/answer mismatch or over length')
    return seq[:-1],n-1,seq[n:],MOVES.index(row['move']),STATES.index(row['state'])


@torch.no_grad()
def features(net, encoded):
    ids, pos = encoded[:2]
    x = torch.tensor([ids], device=net.get_device())
    # Keep only supervised positions. The first one precedes the first reply token.
    return net(x, logits_mode='hidden')[0, pos:].float()


def objective(net,ctrl,encoded,row,aux=.1,*,hidden=None):
    _,_,gold,action,status=encoded
    dev=next(ctrl.parameters()).device
    h = features(net, encoded) if hidden is None else hidden
    move,state=ctrl.inspect(h[0:1])
    z=ctrl.change(h,row['level'],row['tone'])
    pred=net._project_logits(z).float()
    ce=F.cross_entropy(pred,torch.tensor(gold,device=dev))
    lm=F.cross_entropy(move,torch.tensor([action],device=dev))
    ls=F.cross_entropy(state,torch.tensor([status],device=dev))
    return ce+aux*(lm+ls),torch.stack([ce,lm,ls]).detach()


def load_base(args):
    device=torch.device(args.device)
    net,tok,meta=build_model(args.source_dir,args.source_step,device,'eval',attention_backend='sdpa')
    if getattr(getattr(net,'config',None),'text_profile',None)!='native' or not hasattr(net,'_project_logits'):
        raise ValueError("native nanochat GPT only")
    if not meta.get('checkpoint_id') or not meta.get('model_config_sha256'):
        raise ValueError('a versioned checkpoint is required')
    identity={'checkpoint_id':meta['checkpoint_id'],'tokenizer':tokenizer_sha256(tok),
              'model_config_sha256':meta['model_config_sha256']}
    net.eval().requires_grad_(False)
    limit=min(net.config.sequence_len,net.context_policy.runtime_max_len)
    return net,tok,identity,limit


def fit(args,net,tok,identity,limit):
    if args.adapter.exists(): raise FileExistsError(args.adapter)
    if args.steps<1 or not (0<args.lr<math.inf and 0<=args.aux<math.inf): raise ValueError('training options')
    torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    ctrl=Control(net.config.n_embd,args.rank).to(args.device)
    rows=[parse_training_row(line) for line in args.train.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows: raise ValueError('no samples')
    inputs=[encode(tok,r,limit) for r in rows]
    capacity = getattr(args, "feature_cache_mib", 0)
    if type(capacity) is not int or capacity < 0:
        raise ValueError("Expected a nonnegative feature cache size")
    if capacity and (net.training or any(p.requires_grad for p in net.parameters())):
        raise ValueError("Feature caching requires a frozen evaluation backbone")
    # Local row IDs are valid only inside this fit, with one immutable backbone.
    cached = {}
    used = hits = 0
    opt=torch.optim.AdamW(ctrl.parameters(),lr=args.lr,weight_decay=0.)
    order=[]
    losses=[]
    for i in range(args.steps):
        if not order:
            order=list(range(len(rows)))
            rng.shuffle(order)
        j=order.pop()
        opt.zero_grad(set_to_none=True)
        h = cached.get(j)
        if h is not None:
            hits += 1
        elif capacity and i + 1 < args.steps and args.steps > len(rows):
            h = features(net, inputs[j])
            size = h.numel() * h.element_size()
            if used + size <= capacity * 1024**2:
                # A slice of a full FP32 sequence would retain the entire allocation.
                cached[j] = h.clone()
                used += size
        loss,components=objective(net,ctrl,inputs[j],rows[j],args.aux,hidden=h)
        del h
        if not torch.isfinite(loss): raise FloatingPointError('loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(components.cpu().tolist())
    if not all(torch.isfinite(p).all() for p in ctrl.parameters()): raise FloatingPointError('parameters')
    args.adapter.parent.mkdir(exist_ok=True,parents=True)
    with args.adapter.open('xb') as f:
        torch.save(dict(base=identity,schema=SCHEMA,rank=args.rank,weights=ctrl.state_dict()),f)
    return dict(rows=len(rows),steps=args.steps,cache_bytes=used,cache_hits=hits,
                adapter_params=sum(p.numel() for p in ctrl.parameters()),
                mean_ce_move_state=torch.tensor(losses).mean(0).tolist())


def restore(path,net,identity,device):
    bundle=torch.load(path,map_location="cpu",weights_only=True)
    if bundle['base']!=identity or bundle['schema']!=SCHEMA:
        raise ValueError("wrong base, tokenizer or control schema")
    ctrl=Control(net.config.n_embd,bundle['rank'])
    ctrl.load_state_dict(bundle['weights'],strict=True)
    if any(not torch.isfinite(p).all() for p in ctrl.parameters()):
        raise ValueError("non-finite adapter weights")
    return ctrl.to(device).eval()


@torch.no_grad()
def answer(args,net,tok,ctrl,limit):
    ids=tok.render_for_completion({'messages':[{'role':'user','content':args.prompt},
                                   {'role':'assistant','content':''}]})
    if args.max_new<1 or len(ids)+args.max_new>limit: raise ValueError('prompt plus generation exceeds limit')
    if net.training:
        raise ValueError("requires eval mode")
    policy = getattr(net, "context_policy", None) or resolve_context_policy(net.config)
    policy.check_request(len(ids), args.max_new, model=net)
    special={tok.encode_special(s) for s in tok.get_special_tokens()}
    stop=tok.encode_special('<|assistant_end|>')
    result={'stop':'length','level':args.level,'tone':args.tone}
    suffix=[]
    for n in range(args.max_new):
        h = net(torch.tensor([ids + suffix], device=net.get_device()), logits_mode="hidden")[0, -1:]
        if n==0:
            move,state=ctrl.inspect(h)
            result.update(predicted_move=MOVES[int(move.argmax())],predicted_state=STATES[int(state.argmax())])
        z=ctrl.change(h,args.level,args.tone)
        token=int(net._project_logits(z)[0].argmax())
        if token in special:
            result['stop']='end' if token==stop else 'unexpected_special'
            break
        suffix.append(token)
    result['text']=tok.decode(suffix)
    if '\ufffd' in result['text'] and result['stop']=='end':
        result['stop']='invalid_text'
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('fit','answer'))
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--source-step',type=int,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--train',type=Path,default=Path(__file__).with_name('control.jsonl'))
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--aux',type=float,default=.1)
    p.add_argument('--rank',type=int,default=32)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--prompt')
    p.add_argument('--level',type=int,choices=range(4),default=0)
    p.add_argument('--tone',choices=TONES,default='中性')
    p.add_argument('--max-new',type=int,default=64)
    p.add_argument('--feature-cache-mib', type=int, default=0,
                   help='Maximum retained frozen features during fit, in MiB. Zero disables reuse.')
    args=p.parse_args()
    if args.mode=='answer' and not (args.prompt or '').strip(): p.error('need --prompt')
    net,tok,identity,limit=load_base(args)
    if args.mode=='fit': result=fit(args,net,tok,identity,limit)
    else: result=answer(args,net,tok,restore(args.adapter,net,identity,args.device),limit)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__': main()
