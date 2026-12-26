"""Build auditable tables and a self-contained, offline comparison page."""
import statistics as stats
from audit import *
from xml.etree import ElementTree as ET
from itertools import chain
import os

seeds=(73,127,211)
arms=[f"A{i}" for i in range(8)]
extra="A7noreplay Xpos Xbound Xnone Xfixed Xdigit Xsegment A5math A5copy A5both A5long XdigitLong ladder mixed fixedpair practice".split()
def mean(x):return stats.mean(x)
def pct(pair):return 100*pair[0]/pair[1]
def sd(v):return stats.stdev(v) if len(v)>1 else None
def fm(v):return "—" if v is None else f"{v:.2f}"
def collect(root,strict):
    summary=defaultdict(dict);jobs={};stages={};errors=[];lengths=[];samples=[];losses=[]
    titles=next(ast.literal_eval(n.value) for n in ast.parse((root/"frozen/skill_generalization/modules.py").read_text()).body
                if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="TITLES")
    Q={};R={};cases={};forget=[];privacy=[];loss=[];runrows=[]
    for folder in sorted([p.parent for c in ('main','aux') for p in (root/c).glob("*/eval.json")]):
        name=folder.name
        label,seed=name.rsplit("-s",1)
        seed=int(seed)
        if strict:check(root,folder)
        done=read(folder/"done.json")
        result=read(folder/"eval.json")
        score=result["scores"]
        jobs[name]=done
        raw=rows(folder/"eval.jsonl")
        if label in arms+["fixedpair","Xfixed"]:
            panel="blind" if label=="fixedpair" else "challenge"
            fresh=read(folder/(panel+".json"))
            assert fresh["stamp"]["weights"]==done["sha256"] and fresh["results"]==sha(folder/(panel+".jsonl"))
            added=rows(folder/(panel+".jsonl"))
            worked=read(folder/"plan.json")["flags"]["worked"]
            assert len(added)==256
            for r in added:
                gold=r.get("trace",r["a"]) if worked else r["a"]
                assert r["expected"]==gold and r["ok"]==(r["output"]==gold and r["eos"])
            assert [r["q"] for r in added]==[r["q"] for r in rows(root/"aux/blind.jsonl")]
            score.update(fresh["scores"])
            raw+=added
        if strict and label in ("fixedpair","wording"):assert len(raw)==740
        by={}
        for r in raw:
            g,t,q=r['g'],r['t'],r['q']
            key=(g,t,q,r["a"],r.get("trace"))
            idx=Q.setdefault(key,len(Q))
            assert idx not in by
            by[idx]=[r["output"],int(r["ok"]),int(r["eos"]),int(r['expected']!=r['a'])]
            if not r['ok']:
                tag=(name,g,t)
                if tag not in cases:
                    cases[tag]=1
                    errors.append([name,g,t,titles[t-1],q,r["expected"],r["output"],r["eos"]])
            if g=='user':samples.append([name,q,r["output"],r["ok"],r["eos"]])
            if t==23 and r["exposed"]:privacy.append([name,g,q,r["output"],r["exposed4"],r["exposed6"]])
        for g in sorted({r['g'] for r in raw if r['g'].startswith('add') or r['g'] in ('same','rewrite')}):
            z=[r for r in raw if r['g']==g and r['t']==11]
            if z:
                lengths.append([name,g,len(z),sum(r['ok'] for r in z),sum(r["final"] for r in z),
                            sum(r['eos'] for r in z),sum(r['first_ok'] for r in z),sum(r['count_ok'] for r in z),
                            json.dumps(Counter(r['columns'] for r in z),sort_keys=True)])
        seq=[(p.stem,read(p)["scores"]) for p in sorted(folder.glob("stage*.json"))]
        if seq:
            if strict:assert len(seq)==3
            for t in range(1,24):
                k=f"dev/{t}"
                values=[pct(s[k]) for _,s in seq]+[pct(score[k])]
                prior=max(values[:-1]);gap=max(0,prior-values[-1])
                forget.append([name,t,titles[t-1],*values,prior>=90,gap])
            eligible=[r[-1] for r in forget if r[0]==name and r[-2]]
            stages[name]=dict(eligible=len(eligible),drop=max(eligible,default=None),mean=mean(eligible) if eligible else None)
        if "same/23" in score:
            for g in ("same","rewrite"):
                score[g+"/rest21"]=[sum(score[f"{g}/{t}"][j] for t in range(1,24) if t not in (1,11)) for j in (0,1)]
        for g in ('switch','noise','reword'):
            if g not in score:continue
            for grp in range(32):
                v={r['op']:r['ok'] for r in raw if r['g']==g and r['pair']==grp}
                assert len(v)==10
                loss.append([name,g,grp,*(int(v[j]) for j in range(10)),int(all(v[j] for j in (0,1,5,6))),int(all(v.values()))])
        if label in arms:
            assert len(raw)==4848+256
            for other in arms:
                ref=R.get(other+'-s'+str(seed))
                if ref:assert ref["o"].keys()==by.keys()
        summary[label][seed]=score
        R[name]=dict(s=score,o=by,steps=done["steps"],tokens=done["supervised"])
        runrows.append([name,done["steps"],done["rows"],done["seen"],done["supervised"],done["last_loss"],done["delta"],
                        done["peak"],done["seconds"],result['seconds'],len(raw),done["resumed"],str(folder.relative_to(root)),done["sha256"]])
    if strict:
        for a in arms+extra+["wording"]:assert sorted(summary[a])==list(seeds),a
    stat=defaultdict(dict);summaryrows=[];allseeds=[];mods=[]
    for a,V in sorted(summary.items()):
        for k in sorted(set.intersection(*(set(x) for x in V.values()))):
            vals={seed:pct(V[seed][k]) for seed in sorted(V)}
            worst=(max if 'exposed' in k else min)(vals,key=vals.get)
            info=dict(mean=mean(vals.values()),sd=sd(vals.values()),worst=worst,worst_score=vals[worst])
            stat[a][k]=info
            summaryrows.append([a,k,*[vals.get(seed) for seed in seeds],*info.values()])
            allseeds.extend([a,seed,k,*V[seed][k],v] for seed,v in vals.items())
        if "same/23" in stat[a]:
            for t in range(1,24):
                mods.append([a,t,titles[t-1],*chain.from_iterable(stat[a][f"{g}/{t}"].values() for g in ("same","rewrite"))])
    table(root/"runs.csv",[["训练","步数","可用样本","抽中样本","监督Token","末20步损失","输出层变化L2","训练峰值MiB","训练秒","评测秒","题数","恢复步","目录","权重SHA256"],*runrows])
    table(root/"statistics.csv",[["方案","指标","73","127","211","均值%","样本标准差","最差种子","最差准确率%"],*summaryrows])
    table(root/"raw.csv",[["方案","种子","指标","命中","总量","百分比"],*allseeds])
    table(root/"skills.csv",[["方案","编号","能力","新内容%","标准差","最差种子","最差%","改写%","标准差","最差种子","最差%"],*mods])
    table(root/"errors.csv",[["模型","分组","编号","能力","输入","目标","生成","结束"],*errors])
    table(root/"forgetting.csv",[["模型","编号","能力","25%","50%","75%","末步","此前达到90%","下降百分点"],*forget])
    table(root/"privacy.csv",[["模型","分组","合成输入","生成","含完整前四位","含原编号"],*privacy])
    table(root/"user.csv",[["模型","输入","生成","全对","结束"],*samples])
    table(root/"arithmetic.csv",[["模型","分组","题数","全对","末答对","正常结束","首列对","列数对","实际列数直方图"],*lengths])
    table(root/"switch.csv",[["模型","分组","组号","复制","倒序","数字","字母","小写","首","末","长度","遮盖","数字倒序","四项全对","十项全对"],*loss])
    delta=[]
    for a,b in [("A0","A1"),("A0","A2"),("A0","A4"),("A3","A5"),("A5","A6"),("A6","A7"),("A7noreplay","A7"),("mixed","ladder"),("Xfixed","A6")]:
        for t in range(1,24):
            for g in ('same','rewrite'):
                key=f'{g}/{t}'
                vals=[pct(summary[b][s][key])-pct(summary[a][s][key]) for s in seeds if s in summary[a] and s in summary[b]]
                if vals:delta.append([a,b,t,titles[t-1],g,mean(vals),sd(vals),*vals])
    table(root/"transfer.csv",[["起点","终点","编号","能力","任务","平均变化百分点","标准差","73","127","211"],*delta])
    S={a:[stat[a][k]["mean"] for k in ('same','rewrite','rewrite/1','same/11')] for a in arms}
    js=json.dumps(dict(R=R,Q=list(Q),T=titles,S=S),separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
    html=Path(__file__).with_name("viewer.html").read_text().replace('__DATA__',js)
    (root/'compare.html').write_text(html)
    report=dict(stat=stat,jobs=jobs,stages=stages,values=summary,titles=titles,total=sum(r[10] for r in runrows))
    save(root/'summary.json',report)
    print("models",len(R),"rows",report['total'],"unique questions",len(Q))
if __name__=='__main__':collect(Path(sys.argv[1]),'strict' in sys.argv)
