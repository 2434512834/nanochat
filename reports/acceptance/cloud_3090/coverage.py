import collections,gzip,json,regex
from pathlib import Path
root=Path('..')
folder=root/'lccc-13k-smoke-tokenizer'
ranks={bytes.fromhex(x['token_hex']) for x in json.loads((folder/'mergeable_ranks.json').read_text())}
counts={n:collections.Counter() for n in range(1,5)}
with gzip.open(root/'lccc/lccc_base_test.jsonl.gz','rt',encoding='utf-8') as stream:
    for line in stream:
        for text in json.loads(line):
            text=regex.sub(r"(?<=\p{Script=Han}) +(?=\p{Script=Han})", "", text)
            for piece in regex.findall(r'\p{Script=Han}+',text):
                for n,counter in counts.items():
                    counter.update(piece[i:i+n] for i in range(len(piece)-n+1))
report=root/'tokenizer_chinese_quality_report.json'
quality=json.loads(report.read_text())
quality["han_ngram_reference"]="joined ASCII spaces between adjacent Han characters within each utterance for evaluation only"
for n,counter in counts.items():
    sample=counter.most_common(1000)
    quality[f'heldout_top_{n}_han_gram_coverage']=dict(n=len(sample),in_vocab=sum(ngram.encode() in ranks for ngram,_ in sample))
quality['math_context_probe']={'status':'FAIL','failed_probes':7,'atomic_digits_correct':37,'atomic_digits_total':234}
quality['official_name_and_rare_han_coverage']='NOT_TESTED'
report.write_text(json.dumps(quality,indent=2)+'\n')
print(json.dumps(quality,indent=2))
