"""Validate cross-run duplicates and summarize. All rates are across the same 256 test pairs."""
import json,csv,sys
from pathlib import Path
from statistics import mean
from collections import defaultdict
if len(sys.argv) != 2:
    raise SystemExit("usage: summary.py RESULTS_DIRECTORY")
p=Path(sys.argv[1])
def read(name):
    return [json.loads(l) for l in (p/(name+'.jsonl')).read_text().splitlines()]
runs=defaultdict(dict)
def record(group, name, seed, result):
    values=runs[group,name]
    assert seed not in values
    values[seed]=result
for a in read('binding'):
    record('arch',a['arm'],a['seed'],a['curve']['240'])
for a in read('evidence'):
    for probe,result in (('objective',a['curve']['240']),('separator',a['extra_separator'])):
        record(probe,a['arm'],a['seed'],result)
    if a['arm']=='plain':
        assert runs['arch','base'][a['seed']]==a['curve']['240']
for a in read('transfer'):
    assert a['curve']['240']['same']==runs['objective',a['arm']][a['seed']]
    for step,tests in a['curve'].items():
        for test,result in tests.items():
            record(test+step,a['arm'],a['seed'],result)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['probe','arm','pairs42','pairs137','pairs2026','both_pct','single_pct','other_pct','mean_ce'])
for (group,name),values in runs.items():
    assert set(values)=={42,137,2026}
    vals=[values[i] for i in (42,137,2026)]
    w.writerow([group,name,*[r['pairs'] for r in vals],
        *[round(mean(r[k] for r in vals)*scale,4) for k,scale in [('pairs',100/256),('correct',100/512),('other',100/512),('ce',1)]]])
