import hashlib,json,os,random,resource,sys,time
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
from scripts.tokenizer.tok_train import write_tokenizer_artifacts, build_token_bytes
from nanochat.fingerprints import tokenizer_fingerprint
from nanochat.tokenizer.tokenizer import RustBPETokenizer
root=Path('..')
corpus=root/'synthetic.parquet'
if sys.argv[1]=='generate':
    r=random.Random(42)
    chars=[chr(i) for i in range(0x4e00,0x4e00+350)]
    docs=[' '.join(''.join(r.choices(chars,k=8)) for _ in range(12)) for _ in range(2400)]
    pq.write_table(pa.table({'text':docs}),corpus,row_group_size=400)
    raise SystemExit
buffer=int(sys.argv[1])
start=time.perf_counter()
with pq.ParquetFile(corpus) as f:
    meta=time.perf_counter()-start
    table=f.read(columns=['text'])
    decoded=time.perf_counter()-start-meta
start_text=time.perf_counter()
docs=table.column('text').to_pylist()
converted=time.perf_counter()-start_text
start_train=time.perf_counter()
tok=RustBPETokenizer.train_from_iterator(iter(docs),13000,buffer_size=buffer,memory_limit_bytes=512*1024**2)
trained=time.perf_counter()-start_train
output=root/'benchmark-tokenizer'
start_save=time.perf_counter()
write_tokenizer_artifacts(tok,build_token_bytes(tok),output,{})
fp=tokenizer_fingerprint(output)
saved=time.perf_counter()-start_save
stats=tok.get_last_training_stats()
entry=dict(threads=int(os.environ['RAYON_NUM_THREADS']),buffer=buffer,fingerprint=fp,docs=len(docs),chars=sum(map(len,docs)),meta_s=meta,decode_s=decoded,convert_s=converted,train_s=trained,save_s=saved,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,native_stats=stats)
with (root/'matrix.jsonl').open('a') as f: f.write(json.dumps(entry)+'\n')
