"""Single pre-generated challenge panel, no tuning, all original A arms plus Xfixed."""
from score import *
from audit import table
from statistics import mean,stdev
from lowmem import chunked

root=Path(sys.argv[1])
test=rows(root/"aux/blind.jsonl")
ident=bind(root)
codec=Codec(root)
assert len(test)==256 and not {r['q'] for r in test}&{r.get('paired_q',r['q']) for r in rows(root/'data/train.jsonl')}
lines=[]
for name in [*[f'A{i}' for i in range(8)],"Xfixed","fixedpair","wording"]:
    results=[]
    for seed in (73,127,211):
        if name in ("fixedpair","wording"):
            folder=root/"aux"/f"{name}-s{seed}"
            key="blind" if name=="fixedpair" else "eval"
        else:
            folder=root/'main'/f"{name}-s{seed}"
            assert json.loads((folder/'plan.json').read_text())["identity"]==ident
            key="challenge"
            evaluate(folder,codec,test,prefix=key)
        px=rows(folder/(key+".jsonl"))
        assert [r['q'] for r in px if r['g']=='blind']==[r['q'] for r in test]
        info=json.loads((folder/(key+'.json')).read_text())
        assert chunked(folder/(key+'.jsonl'))==info["results"]
        results.append(info["scores"])
        gc.collect()
    for k in ('blind/1','blind/11','blind/final'):
        values=[v[k][0]/v[k][1]*100 for v in results]
        lines.append([name,k,*values,mean(values),stdev(values),min(values)])
table(root/'blind_transfer.csv',[['方案','挑战','73','127','211','均值','标准差','最差'],*lines])
