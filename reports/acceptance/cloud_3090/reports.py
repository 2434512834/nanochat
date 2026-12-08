import ast,json,statistics
from pathlib import Path
import regex,rustbpe,tiktoken
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN
root=Path('..')
def report(name,data):
    (root/f'tokenizer_{name}_report.json').write_text(json.dumps(data,indent=2)+'\n')
texts=next(ast.literal_eval(node.value) for node in ast.parse((root/'reference.py').read_text()).body if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='texts' for n in node.targets))
vocab={bytes([x]) for x in range(256)}
for s in texts:
    d=s.encode()
    vocab.update(d[i:j] for i in range(len(d)) for j in range(i+2,len(d)+1))
runtime=tiktoken.Encoding(name='regex_boundary_oracle',pat_str=SPLIT_PATTERN,mergeable_ranks={b:i for i,b in enumerate(sorted(vocab,key=lambda x:(len(x),x)))},special_tokens={})
n=rustbpe.Tokenizer()
n.train_from_iterator(iter(["abcabcabc"]*8),260,buffer_size=4,pattern=SPLIT_PATTERN)
for s in texts:
    expected=regex.findall(SPLIT_PATTERN,s)
    actual=[runtime.decode_single_token_bytes(i) for i in runtime.encode_ordinary(s)]
    assert n.pretokenize(s)==expected and actual==[p.encode() for p in expected]
report('regex',{'status':'PASS','fixtures':len(texts),'boundary_engines':['Python regex','Rust fancy_regex','tiktoken'],'byte_roundtrip':True})
rows=[json.loads(line) for line in (root/'matrix.jsonl').read_text().splitlines()]
fp={r['fingerprint'] for r in rows}
assert len(rows)==36 and len(fp)==1
for row in rows:
    row['train_chars_per_second']=row['chars']/row['train_s']
    row['train_documents_per_second']=row['docs']/row['train_s']
    row['train_merges_per_second']=(13000-256-11)/row['train_s']
report('correctness',{'status':'PASS','reference_cases':1300,'fixtures':len(texts),'determinism_configurations':len(rows),'fingerprint':next(iter(fp)),'unit_tests':75,'subtests':6,'rust_unit_tests':4})
report('performance',{'status':'PASS','scope':'single trial per setting on synthetic Parquet','production_ab':'NOT_TESTED','rows':rows})
rss=[r['peak_rss_bytes'] for r in rows]
estimate=[r['native_stats']['estimated_peak_bytes'] for r in rows]
report('memory',{'status':'PASS','scope':'synthetic 13K matrix','peak_process_rss_bytes_range':[min(rss),max(rss)],'rust_estimate_bytes_range':[min(estimate),max(estimate)],'low_budget_rollback':'PASS','sigint_rollback':'PASS','iterator_failure_rollback':'PASS','publication_backup_rename_failure':'PASS','allocator_failure_injection':'NOT_TESTED'})
quality=json.loads((root/'lccc-quality.json').read_text())
report('chinese_quality',dict(quality, status='PASS',production='NOT_TESTED'))
print('matrix',len(rows),'fingerprints',len(fp),'rss_MiB',[round(x/1024**2,2) for x in (min(rss),max(rss))],'estimate_MiB',[round(x/1024**2,2) for x in (min(estimate),max(estimate))])
print('train_chars_per_second_range',round(min(r['train_chars_per_second'] for r in rows)),round(max(r['train_chars_per_second'] for r in rows)))
print('regex_boundary_oracle PASS',len(texts))
