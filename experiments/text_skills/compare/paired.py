"""Descriptive paired comparisons. No LLM calls. Same task and budget in each stratum."""
import argparse,json,random,statistics
from collections import Counter, defaultdict
from pathlib import Path

def summarize(records,n_boot=5000,seed=17):
    if type(n_boot)!=int or n_boot<500:raise ValueError('minimum 500 draws')
    groups=defaultdict(lambda:defaultdict(list))
    seen=set()
    for row in records:
        key=tuple(row[k] for k in ('target','track','skill','kind'))
        if not all(isinstance(v,str) and v.strip() for v in (*key,row['group'],row['id'])):
            raise ValueError('missing stratum or identity')
        if key+ (row['id'],) in seen:raise ValueError('duplicate comparison')
        seen.add(key+(row['id'],))
        if key[-1]=='writing':
            verdict=row['outcome']
            score={'win':1.,'tie':.5,'loss':0.,'both_failed':0.}[verdict]
        elif key[-1]=='objective':
            a,b=row['ours'],row['theirs']
            if type(a)!=bool or type(b)!=bool:raise ValueError('expected boolean passes')
            score=float(int(a)-int(b))
            verdict=('both_passed' if a else 'both_failed') if a==b else ('win' if a else 'loss')
        else:raise ValueError('expected writing or objective')
        groups[key][row['group']].append((score,verdict))
    if not groups:raise ValueError('empty comparison')
    report=[]
    for key,b in sorted(groups.items()):
        rng=random.Random(seed)
        scores=[statistics.fmean(s for s,_ in b[k]) for k in sorted(b)]
        counts=Counter(v for items in b.values() for _,v in items)
        n=len(scores)
        stat=statistics.fmean(scores)
        # Every independent scenario gets equal weight. No normality assumption.
        ci=None
        if n>1 and len(set(scores))>1:
            dist=sorted(statistics.fmean(rng.choices(scores,k=n)) for _ in range(n_boot))
            ci=[dist[int((n_boot-1)*p)] for p in (.025,.975)]
        report.append(dict(zip(('target','track','skill','kind'),key),metric='paired_gap' if key[-1]=='objective' else 'blind_score',
             scenario_mean=stat,scenarios=n,pairs=sum(counts.values()),counts=dict(counts),bootstrap95=ci,
             caution='Unavailable or descriptive only. Do not infer equivalence.' if ci is None or n<30 else 'Check dependence, coverage and critical failures separately.'))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',type=Path)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--draws',type=int,default=5000)
    args=p.parse_args()
    with args.pairs.open(encoding='utf8') as f:
        a=summarize((json.loads(line) for line in f if line.strip()),args.draws,args.seed)
    print(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2))
