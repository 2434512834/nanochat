"""Same content budget as fixedpair. Swap instruction wrappers, then use a fresh challenge."""
import random
from score import *
from supplement import write_once
from corpus import row,trace
import lowmem as low
for module in (low.engine_v2,low.driver,low.score):module.digest=low.chunked
root=Path(sys.argv[1])
ident=bind(root)
codec=Codec(root)
data=rows(root/"aux/A5both-train.jsonl")
held=rows(root/"data/held.jsonl")
probe=[r for r in held if r["t"] in (1,11)]
rng=random.Random(78271)
used=set()
def signature(r):
    if r["t"]==1:return r["a"]
    if r["t"]==11:
        m=re.search(r"(\d+)\+(\d+)",r['q'])
        return tuple(sorted(map(int,m.groups())))
used.update(signature(r) for r in rows(root/"data/train.jsonl")+held)
used.update(re.findall("[A-Z0-9]{2,}",'\n'.join(r["q"]+r.get("paired_q","") for r in rows(root/"data/train.jsonl")+held)))
# New frozen test instructions. No tuning on individual failures in this panel.
fresh=[]
for t in (1,11):
    for i in range(128):
        while True:
            if t==1:
                s=''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',k=2+i%7))
                if s in used:continue
                q=["把「{}」照搬一遍。","对照原文写出{}，别添字","我只想看到{}本身","这串{}请复述一下"][i%4]
                fresh.append(row(t,q.format(s),s,'blind'));used.add(s)
            else:
                a,b=rng.sample(range(10,100),2)
                key=tuple(sorted((a,b)))
                if key in used:continue
                q=["这道加法题{}得多少呀","请解「{}」并列步骤","我想核算一下{}","列出{}的计算过程和总数"][i%4]
                fresh.append(row(t,q.format(f"{a}+{b}"),a+b,'blind',trace=trace(a,b)));used.add(key)
            break
changed=[]
for r in data:
    if r.get("primitive") or r["q"]=="复制ABC给我":changed.append(r);continue
    s=r["a"] if r["t"]==1 else re.search(r"\d+\+\d+",r["q"])[0]
    start=rng.choice(["","麻烦","现在","能不能","能帮我","请你","拜托","给我"])
    end=rng.choice(["","！","可以吗","就行","好吗","一下","谢谢","吧"])
    x=rng.choice(["照抄{}","把{}重新写一遍","复制{}","将{}抄回来","{}原样返回","不要改变{}"]) if r["t"]==1 else rng.choice(["计算{}","{}是多少","给出{}的结果","求{}","{}等于多少","{}请分步相加"])
    body=rng.choice(["{}","【{}】","{}","：{}","“{}”"])
    changed.append({**r,'q':start+x.format(body.format(s))+end})
assert [signature(r) for r in data]==[signature(r) for r in changed]
assert not {r['q'] for r in changed+data}&{r['q'] for r in probe+fresh}
assert len(set(r['q'] for r in changed))==len(changed)
write_once(root/'aux/wording-train.jsonl',changed)
write_once(root/'aux/blind.jsonl',fresh)
for seed in (73,127,211):
    job=root/'aux'/f"wording-s{seed}"
    train(job,codec,changed,ident+":"+digest(Path(__file__))+":"+digest(root/'aux/wording-train.jsonl'),3072,seed,"Xfixed",width=96)
    evaluate(job,codec,probe+fresh)
    other=root/'aux'/f"fixedpair-s{seed}"
    assert json.loads((job/'done.json').read_text())['supervised']==json.loads((other/'done.json').read_text())['supervised']
    evaluate(other,codec,fresh,prefix="blind")
    gc.collect()
