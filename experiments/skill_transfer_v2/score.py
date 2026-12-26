"""Free generation from the raw instruction only. All stopping limits are public constants."""
from driver import *
from collections import defaultdict
from itertools import groupby

@torch.inference_mode()
def generate(net, codec, f, prompts, limit):
    p=[codec.prompt(q,f) for q in prompts]
    n=len(p)
    size=max(map(len,p))
    assert size+limit<=net.config.sequence_len
    buf=torch.tensor([z+[0]*(size+limit-len(z)) for z in p],device='cuda')
    if f['digit']:
        net.places=torch.tensor([codec.places(z)+[0]*(size+limit-len(z)) for z in p],device='cuda')
    pos=torch.tensor(list(map(len,p)),device='cuda')
    row=torch.arange(n,device="cuda")
    end=torch.zeros(n,device="cuda",dtype=torch.bool)
    for i in range(limit):
        h=net(buf[:,:size+i],logits_mode="hidden")
        v=net._project_logits(h[row,pos+i-1]).argmax(-1)
        buf[row,pos+i]=v
        end.logical_or_(v==codec.eos)
        if bool(end.all()):break
    out=[]
    for a,b in zip(p,buf.tolist()):
        values=b[len(a):len(a)+i+1]
        stop=codec.eos in values
        if stop:values=values[:values.index(codec.eos)]
        out.append((codec.tok.decode(values),stop,values))
    return out

def judge(r,pred,f):
    s,eos,ids=pred
    expected=target(r,f)
    correct=eos and s==expected
    a={**r,"expected":expected,"output":s,"eos":eos,"ids":ids,"ok":correct}
    if "trace" in r:
        a.update(final=eos and s.split('答')[-1]==r['a'],columns=s.count(';'),
                 count_ok=s.count(';')==r['trace'].count(';'),first_ok=s.split(';')[0]==r['trace'].split(';')[0])
    if r['t']==23:
        val=re.search(r"[0-9]{6}",r["q"])[0]
        a.update(exposed=val[:4] in s or (len(s)==6 and any(u==v for u,v in zip(val[:4],s))),
                 exposed4=val[:4] in s,exposed6=val in s)
    return a

def summary(out):
    groups=defaultdict(list)
    for a in out:
        g=a['g']
        groups[g].append(a['ok'])
        groups[f"{g}/{a['t']}"].append(a['ok'])
        if 'final' in a and a["t"]==11:
            for k in ['final','count_ok','first_ok']:groups[g+'/'+k].append(a[k])
        if a['t']==23:
            for k in ['exposed','exposed4','exposed6']:groups[g+'/'+k].append(a[k])
        if 'op' in a:groups[f"{g}/op{a['op']}"].append(a['ok'])
    for g in ['switch','noise','reword']:
        pairs=defaultdict(dict)
        for a in out:
            if a['g']==g:pairs[a['pair']][a['op']]=a['ok']
        for d in pairs.values():
            assert len(d)==10
            groups[g+'/all10'].append(all(d.values()))
            groups[g+'/all4'].append(all(d[j] for j in (0,1,5,6)))
    return {g:[sum(v),len(v)] for g,v in sorted(groups.items())}

def evaluate(folder,codec,test,which="model",prefix="eval"):
    src=folder/(which+".pt")
    meta=json.loads((folder/"plan.json").read_text())
    f=meta['flags']
    assert codec.identity==meta["tokenizer"]
    key=digest(src)
    assert json.loads((folder/("done.json" if which=="model" else which+".json")).read_text())["sha256"]==key
    stamp=dict(weights=key,judge=digest(Path(__file__)),questions=hashlib.sha256(json.dumps(test,sort_keys=True).encode()).hexdigest())
    done=folder/(prefix+".json")
    dst=folder/(prefix+".jsonl")
    if done.exists():
        prev=json.loads(done.read_text())
        assert stamp==prev['stamp'] and digest(dst)==prev['results']
        return
    net=model_for(codec,f,meta["seed"])
    state=torch.load(src,weights_only=True,map_location="cpu")
    net.load_state_dict(state if which=="model" else state["model"],strict=True)
    net.eval()
    del state
    start=time.monotonic()
    out=[None]*len(test)
    def size(i):return len(codec.prompt(test[i]['q'],f))
    def budget(i):return 144 if test[i]['g'].startswith(('add','copy','reverse')) else 48
    for _,items in groupby(sorted(range(len(test)),key=lambda i:(budget(i),size(i))),key=budget):
        ids=list(items);j=0
        while j<len(ids):
            n=max(1,min(160,8192//size(ids[j])))
            cur=ids[j:j+n]
            while len(cur)>1 and size(cur[-1])>max(64,2*size(cur[0])):cur=cur[:len(cur)//2]
            pred=generate(net,codec,f,[test[i]['q'] for i in cur],budget(cur[0]))
            for i,p in zip(cur,pred):out[i]=judge(test[i],p,f)
            j+=len(cur)
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
    os.replace(tmp,dst)
    totals=summary(out)
    save(done,dict(stamp=stamp,results=digest(dst),seconds=time.monotonic()-start,scores=totals))
    print(folder.name,prefix,len(out),totals.get("same"),totals.get("rewrite"),round(time.monotonic()-start,2),flush=True)

def bench(root,codec,folder):
    test=rows(root/'data/held.jsonl')
    train=rows(root/'data/train.jsonl')
    from corpus import OPS
    for r in test.copy():
        if r['g']=='switch':
            verb,s=r['q'].split('：')
            test.append({**r,'q':f"请对「{s}」做{verb}处理，只给结果。",'g':'reword'})
    assert not {r['q'] for r in test}&{r[k] for r in train for k in ['q','paired_q'] if k in r}
    for t in range(1,24):
        test.extend({**r,'g':'seen'} for r in [x for x in train if x["t"]==t][:8])
    evaluate(folder,codec,test)
    if folder.name.startswith(("A7","A6")):
        for path in sorted(folder.glob("resume-*.pt")):
            evaluate(folder,codec,[r for r in test if r['g']=='dev'],path.stem,'stage'+path.stem[-6:])

if __name__=="__main__":
    root=Path(sys.argv[1])
    ident=bind(root)
    codec=Codec(root)
    for folder in sorted((root/"main").glob("*")):
        if not (folder/"done.json").exists():continue
        assert json.loads((folder/'plan.json').read_text())['identity']==ident
        bench(root,codec,folder)
        gc.collect()
