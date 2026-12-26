"""Independent data and score checks. Execute with system python3 on WSL."""
import csv,hashlib,json,re,sys,unicodedata,ast
from pathlib import Path
from collections import Counter,defaultdict
def read(p):return json.loads(p.read_text(encoding="utf8"))
def rows(p):return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def table(p,data):
    with p.open("w",encoding="utf-8-sig",newline="") as file:csv.writer(file).writerows(data)
def history(root,original):
    info={}
    for src,t in [('overview','paired'),('extra','sums')]:
        ref=read(original/'evidence'/f'{src}.json')[t]
        for k,v in ref.items():
            if not k.endswith('127'):continue
            path=root/'history'/t/k
            x=read(path/'metrics.json')
            assert x['data_sha256']==v["data_sha256"]==sha(path/'data.jsonl')
            def scores(z):
                ans={}
                for g in ("same","rewrite","three","train"):
                    counts=[a for name,a in z["scores"].items() if name.split('-')[-1]==g and (g!="train" or name==g)]
                    if counts:ans[g]=list(map(sum,zip(*counts)))
                return ans
            info[k]=dict(data=x["data_sha256"],old=scores(v),new=scores(x),steps=x["steps"])
    p=root/'history/reload/predictions.jsonl'
    h=sha(p)
    assert h==sha(original/'copy192/predictions.jsonl')
    info['cross']=dict(sha256=h,count=len(rows(p)))
    save(root/'history/check.json',info)
    return info

def data(root):
    learn=rows(root/'data/train.jsonl')
    held=rows(root/'data/held.jsonl')
    def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize("NFKC",s).casefold())
    def sums(rr):return {tuple(sorted(map(int,re.search(r'(\d+)\+(\d+)',r["q"]).groups()))) for r in rr if r["t"]==11 and not r.get("primitive")}
    def mask(rr):return {re.search("[0-9]{6}",r["q"])[0] for r in rr if r["t"]==23}
    totals=dict(train=len(learn),held=len(held),overlap_sum=len(sums(learn)&sums(held)),overlap_sensitive=len(mask(learn)&mask(held)))
    for paired in [True,False]:
        tr=[r.get("paired_q",r["q"]) if paired else r["q"] for r in learn]
        ts=[r["q"] for r in held]
        common=set(map(norm,tr))&set(map(norm,ts))
        assert not set(tr)&set(ts)
        totals[str(paired)]=dict(exact=len(set(tr)&set(ts)),normalized=len(common),examples=sorted(common)[:20])
    assert not totals['overlap_sum'] and not totals['overlap_sensitive']
    for t in range(1,24):
        seq=[r for r in held if r["t"]==t]
        orig={r["i"]:r["a"] for r in seq if r["g"]=="same"}
        alt=[r for r in seq if r["g"]=="rewrite"]
        assert len(orig)==len(alt)==64 and all(r["a"]==orig[r["i"]] for r in alt)
        assert Counter(r['template'] for r in alt)=={k:16 for k in range(4)}
    for r in held+learn:
        if r['t']==11 and not r.get("primitive"):
            a,b=map(int,re.search(r'(\d+)\+(\d+)',r["q"]).groups())
            assert str(a+b)==r['a']
            cols,result=r["trace"].split("答")
            assert result==r['a']
            c=0
            for j,x in enumerate(cols[:-1].split(';')):
                u,v=a//(10**j)%10,b//(10**j)%10
                assert x==f"{u}+{v}+{c}={u+v+c:02}"
                c=(u+v+c)//10
            assert j+1==len(str(a))
    save(root/'data_check.json',totals)
    return totals

def check(root,folder):
    data=rows(folder/"eval.jsonl")
    result=read(folder/"eval.json")
    meta=read(folder/"plan.json")
    assert sha(folder/"model.pt")==result["stamp"]["weights"]==read(folder/"done.json")["sha256"]
    assert sha(folder/"eval.jsonl")==result["results"]
    assert sha(Path(__file__).with_name('score.py'))==result["stamp"]["judge"]
    answer=defaultdict(list)
    for r in data:
        gold=r.get('trace',r['a']) if meta["flags"]["worked"] else r["a"]
        assert r['expected']==gold and r["ok"]==(r['eos'] and r["output"]==gold)
        answer[r["g"]].append(int(r["ok"]))
    for g,v in answer.items():assert result["scores"][g]==[sum(v),len(v)]
    if folder.parent==root/'main' and re.fullmatch("A[0-7]-s[0-9]+",folder.name):
        assert folder.name==meta["name"]+"-s"+str(meta["seed"])
        assert len(data)==4848 and len(answer["same"])==len(answer["rewrite"])==1472
        assert len(rows(folder/"eval.jsonl"))==len({r["q"] for r in data})
    elif folder.name.startswith(('practice-', 'fixedpair-')):
        assert len(data)==484 and len(answer["same"])==len(answer["rewrite"])==128
    elif folder.name.startswith("wording-"):
        assert len(data)==740 and len(answer["blind"])==256
    return len(data)
if __name__=="__main__":
    root=Path(sys.argv[1])
    print(data(root))
    print(history(root,Path(sys.argv[2])))
    print(sum(check(root,p.parent) for cat in ('main','aux') for p in (root/cat).glob('*/eval.json')))
