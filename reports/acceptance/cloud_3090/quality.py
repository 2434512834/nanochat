import gzip,itertools,json,math,os,signal
from pathlib import Path
from nanochat.tokenizer.tokenizer import RustBPETokenizer,SPLIT_PATTERN
from scripts.tokenizer.tok_train import write_tokenizer_artifacts,build_token_bytes
from nanochat.fingerprints import tokenizer_fingerprint
import rustbpe
root=Path('..')
def texts(split,limit=None):
    with gzip.open(root/'lccc'/f'lccc_base_{split}.jsonl.gz','rt',encoding='utf-8') as f:
        for line in itertools.islice(f,limit):
            yield ' '.join(json.loads(line))
tok=RustBPETokenizer.train_from_iterator(texts('train',30000),13000,buffer_size=2048,memory_limit_bytes=1024**3)
out=root/'lccc-13k-smoke-tokenizer'
write_tokenizer_artifacts(tok,build_token_bytes(tok),out,{'scope':'smoke_lccc_30000'})
count=chars=bytes_=ids_n=byte_ids=0
for text in texts('test'):
    ids=tok.encode_ordinary(text)
    data=text.encode()
    assert b''.join(tok.decode_single_token_bytes(i) for i in ids)==data
    count+=1
    chars+=len(text)
    bytes_+=len(data)
    ids_n+=len(ids)
    byte_ids+=sum(i<256 for i in ids)
report={'scope':'LCCC-base first 30000 train and complete separate test split','vocab':tok.get_vocab_size(),'fingerprint':tokenizer_fingerprint(out),'test_docs':count,'chars_per_token':chars/ids_n,'bytes_per_token':bytes_/ids_n,'single_byte_token_share':byte_ids/ids_n,'fixed_width_bits_per_byte':math.ceil(math.log2(13000))*ids_n/bytes_}
(root/'lccc-quality.json').write_text(json.dumps(report,indent=2))
print(report)
n=rustbpe.Tokenizer()
n.train_from_iterator(iter(['abcabcabc']*8),260,buffer_size=4,pattern=SPLIT_PATTERN)
old=n.get_mergeable_ranks()
def interrupted():
    for i in range(15):
        if i==8: os.kill(os.getpid(),signal.SIGINT)
        yield 'abcabcabc'
try: n.train_from_iterator(interrupted(),260,buffer_size=4,pattern=SPLIT_PATTERN)
except KeyboardInterrupt: assert n.get_mergeable_ranks()==old
else: raise AssertionError('missing KeyboardInterrupt')
print('PASS SIGINT rollback')
