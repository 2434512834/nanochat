"""Aggregate the two matched outputs. Reject missing runs, including under python -O."""
import json,sys
from pathlib import Path
def load(path):return [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines() if s.strip()]
def main():
    paths=sys.argv[1:]
    if len(paths)!=2: raise SystemExit("expected two paths")
    runs,paired=map(load,paths)
    def key(r):return r['seed'],r['steps']
    table={(r['mode'],*key(r)):r for r in runs}
    expected={(seed,n) for seed in (11,22,33) for n in (60,120,240)}
    if (len(table)!=len(runs) or len(paired)!=len(expected) or {key(r) for r in paired}!=expected
            or set(table)!={('baseline',*k) for k in expected}):
        raise ValueError("Missing or duplicate runs")
    for r in paired:
        if r['greedy']!=table[('baseline',*key(r))]['exact']:
            raise ValueError("Plain model replay disagrees")
    for n in sorted({r['steps'] for r in runs}):
        rows=[r for r in paired if r['steps']==n]
        s={k:sum(r[k] for r in rows) for k in ('n','greedy','shortlist_first','rescored','reranked_vs_first','fixed','broken')}
        print(n,json.dumps(s))
if __name__=='__main__':main()
