"""Prepare development probes from local, non-test HF Arrow files. No holdout access."""
import argparse
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from eval.prepare import convert
from eval.fixed_scoring import sha256_file, load_suite


def prepare(root, cache, ceval_root=None):
    root.mkdir(parents=True,exist_ok=False)
    matrix = {}
    corpus = root/"language.jsonl"
    with corpus.open("x",encoding="utf8") as out:
        parquet = next(Path("data/base/val").glob("*.parquet"))
        for row in next(pq.ParquetFile(parquet).iter_batches(batch_size=512,columns=["text"])).to_pylist():
            print(json.dumps(row,ensure_ascii=False),file=out)
    rules = json.loads(Path("eval/strict_policy.json").read_bytes())["metrics"]
    for key in ("validation_loss","bpb"):
        matrix[key] = dict(rules[key],type="language",corpus=str(corpus),window=2048,
                           sha256=sha256_file(corpus),device="cuda")
    for name,glob,limit,budget in [
        ("ceval","ceval___ceval-exam/logic/*/*/ceval-exam-val.arrow",300,8),
        ("gsm8k","openai___gsm8k/main/*/*/gsm8k-train.arrow",200,64)]:
        if name == "ceval" and ceval_root:
            shards = sorted(ceval_root.glob("*/val-*.parquet"))
            if len({p.parent for p in shards}) != 52:
                raise ValueError("Expected all 52 C-Eval validation subjects")
            rows = [row for path in shards for row in pq.ParquetFile(path).read().to_pylist()]
        else:
            source = sorted(cache.glob(glob))[-1]
            rows = pa.ipc.open_stream(source).read_all().slice(0,limit).to_pylist()
        suite = root/(name+".jsonl")
        from nanochat.training_routes.admission import prompt_key
        unique, conflicts = {}, set()
        for i,row in enumerate(rows):
            case = convert(name,row,i)
            key = prompt_key(case["messages"][0]["content"])
            if key in unique and unique[key]["answer"] != case["answer"]:
                conflicts.add(key)
            unique.setdefault(key, case)
        for key in conflicts:
            del unique[key]
        print(name, "raw", len(rows), "unique", len(unique), "conflicting groups removed", len(conflicts))
        with suite.open("x", encoding="utf8") as dest:
            for case in unique.values():
                print(json.dumps(case,ensure_ascii=False),file=dest)
        sha = sha256_file(suite)
        load_suite(suite,expected_sha256=sha)
        matrix[name] = dict(rules[name],type="fixed",suite=str(suite),sha256=sha,device="cuda",
                            max_new_tokens=budget,min_samples=len(unique))
    (root/"pilot.json").write_text(json.dumps(dict(capabilities=matrix),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,default=Path.home()/".cache/huggingface/datasets")
    p.add_argument("--ceval-root",type=Path)
    args = p.parse_args()
    prepare(args.output,args.cache,args.ceval_root)
