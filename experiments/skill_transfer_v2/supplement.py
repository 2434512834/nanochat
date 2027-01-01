"""Additional matched controls and recovery tests, independent of main training."""
import random
from score import *
from corpus import row,dump
from addition import trace

def write_once(path,items):
    if path.exists():assert rows(path)==items
    else:dump(path,items)

def fault(root,codec,ident,data):
    folder=root/'fault2'
    def go(kind,stop=None,key=ident):
        train(folder/kind,codec,data,key,24,127,"A6",stop=stop)
    go("whole")
    for case in ["split","damage"]:
        base=folder/case
        if not (base/'done.json').exists():
            go(case,12)
            try:go(case,12,ident+"-foreign")
            except ValueError as exc:assert "identity" in str(exc)
            else:raise AssertionError("wrong input admitted")
            if case=="damage":
                p=base/"resume-000012.pt"
                p.rename(base/'saved-12.pt')
                p.with_suffix(".json").rename(base/'saved-12.json')
                p.write_bytes(b"truncated")
            go(case)
        resume=json.loads((base/'done.json').read_text())['resumed']
        def state(p):return torch.load(p/'model.pt',map_location='cpu',weights_only=True)
        ref=state(folder/'whole')
        got=state(base)
        equal=[k for k in ref if torch.equal(ref[k],got[k])]
        result=dict(resumed=resume,trace=digest(folder/'whole/trace.json')==digest(base/'trace.json'),
                    tensors=len(ref),equal=len(equal),identity_rejected=True)
        save(base/"check.json",result)
        print(case,result)
        assert resume==(6 if case=='damage' else 12) and result["trace"] and len(ref)==len(equal)

def additions(data,test):
    more=[];rng=random.Random(1122)
    used={tuple(sorted(map(int,re.search(r"(\d+)\+(\d+)",r["q"]).groups()))) for r in test if r['g'].startswith("add")}
    for n in [3,4]:
        i=0
        while i<256:
            a,b=rng.sample(range(10**(n-1),10**n),2)
            k=tuple(sorted((a,b)))
            if k in used:continue
            used.add(k);i+=1
            more.append(row(11,f"计算{a}+{b}",a+b,trace=trace(a,b)))
    return [r for r in data if r['t']==11]+more

def distance(codec):
    rng=random.Random(626)
    train=[];test=[]
    for n in [128,256,512,1024,2048,4096,8192]:
        for i in range(204 if n<=512 else 12):
            keys=rng.sample('ABCDEFGH',4)
            values=rng.sample(range(10,100),4)
            j=i%3
            kv=[f"|{a}={b}|" for a,b in zip(keys,values)]
            # Adjacent pipes can merge into one BPE id. Measure with both gaps present.
            s=kv[0]+"0"+kv[1]+"0"+kv[2]+kv[3]+"?"+keys[j]
            gap=n-len(codec.prompt(s,flags("A1")))+2
            # Random digits separate four independent records. Verify the exact token count.
            def fill(m):return ''.join(rng.choices('0123456789',k=m))
            gap1=gap//2
            q=kv[0]+fill(gap1)+kv[1]+fill(gap-gap1)+kv[2]+kv[3]+"?"+keys[j]
            assert len(codec.prompt(q,flags("A1")))==n
            istrain=n<=512 and i>=12
            (train if istrain else test).append(row(8,q,values[j],'train' if istrain else f'ctx{n}',position=j,length=n))
    assert len({x['q'] for x in train+test})==len(train+test)
    return train,test

def run(root,actions):
    ident=bind(root)
    codec=Codec(root)
    data=rows(root/"data/train.jsonl");test=rows(root/"data/held.jsonl")
    aux=root/"aux"
    aux.mkdir(exist_ok=True)
    if 'fault' in actions:fault(root,codec,ident,data)
    def trial(name,seed,subset,evalset,steps=768,batch=24,width=128):
        path=aux/(name+"-train.jsonl")
        write_once(path,subset)
        job=aux/f"{name}-s{seed}"
        train(job,codec,subset,ident+":"+digest(path)+":"+digest(Path(__file__)),steps,seed,name,batch,width)
        evaluate(job,codec,evalset)
        gc.collect()
    if "ctx" in actions:
        trainset,probe=distance(codec)
        write_once(aux/"distance.jsonl",probe)
        trial("A1distance",127,trainset,probe,1024,8,528)
    for seed in [73,127,211]:
        if "replay" in actions:
            name="A7noreplay"
            job=root/"main"/f"{name}-s{seed}"
            train(job,codec,data,ident,3072,seed,name)
            bench(root,codec,job)
        if "special" in actions:
            plus=additions(data,test)
            for name,t in [("A5copy",1),("A5math",11),("A5both",0),("A5long",11),("XdigitLong",11)]:
                subset=plus if "long" in name.lower() else [r for r in data if r['t'] in ([t] if t else [1,11])]
                probe=[r for r in test if r['t'] in ([t] if t else [1,11]) and r['g']!="dev"]
                trial(name,seed,subset,probe,1536 if "long" in name.lower() else 768)
        if "ablations" in actions:
            for name in ["Xpos","Xbound","Xfixed","Xdigit","Xsegment","Xnone"]:
                job=root/"main"/f"{name}-s{seed}"
                train(job,codec,data,ident,3072,seed,name)
                evaluate(job,codec,[r for r in test if r['g'] in ('same','rewrite','user','add3','copy9','copy16','switch')])
                gc.collect()

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
