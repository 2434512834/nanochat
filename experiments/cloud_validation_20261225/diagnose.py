"""Read-only development diagnostics. No benchmark answers are used in training."""
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import zipfile

import pyarrow.parquet as pq

from data import capability_tasks as tasks
from data.parquet.quality import normalized_hash, evaluate_quality
from nanochat.tokenizer import RustBPETokenizer
from scripts.prepare_formal_data import mid_rows

ARCHIVE = Path("/hy-tmp/datasets/LongBench/5afff9c4ce0cc52104d7eb8c5ea4888846931041/data.zip")
SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
LCCC = Path("/hy-tmp/datasets/LCCC-Base/parquet/lccc_base")
BPE = Path("/hy-tmp/lccc-bpe/tokenizer")
CODE = re.compile(r"G[0-9]{6}([UVZ])[0-9]{2}")


def baseline(messages):
    # No domain, IDs, ground truth or assistant history.
    users = [m["content"] for m in messages if m["role"] == "user"]
    codes = {m[1]: m[0] for m in CODE.finditer("\n".join(users))}
    question = users[-1]
    if "有记录只写代号" in question:
        return tasks.UNKNOWN if "Z" in codes else next(iter(codes.values()))
    role = "U" if "更新前" in question else "V" if "当前" in question else "Z"
    return codes[role]


def shortcut():
    _, cases = tasks.generate_split("dev", 1000, 42)
    rng = random.Random(42)
    maps = {}
    scores = [Counter(), Counter()]
    totals = Counter()
    for row in cases:
        task = row["domain"]
        if task not in {"memory_current","memory_previous","memory_other"} and not task.startswith("grounding_"):
            continue
        # Preserve each fact, its later mentions and its answer under relabeling.
        entity = CODE.search(row["messages"][0]["content"])[0][:7]
        if entity not in maps:
            maps[entity] = dict(zip("UVZ", rng.sample("UVZ", 3)))
        def change(text):
            return CODE.sub(lambda m: m[0][:7]+maps[entity][m[1]]+m[0][-2:], text)
        new = [dict(m, content=change(m["content"])) for m in row["messages"]]
        scores[0][task] += baseline(row["messages"]) == row["answer"]
        scores[1][task] += baseline(new) == change(row["answer"])
        totals[task] += 1
    assert len(maps) == 1000 and totals.total() == 6000
    return dict(original=scores[0], shuffled=scores[1], total=totals,
                sums=[s.total() for s in scores])


def boundary():
    # Compile just the candidate function in memory. Do not edit production files.
    src = inspect.getsource(mid_rows)
    assert src.count("len(docs)-64") == 1
    scope = {}
    exec(src.replace("len(docs)-64", "len(docs)-63"), mid_rows.__globals__, scope)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for domain in ("film", "travel", "music"):
            (Path(tmp)/domain).mkdir()
            (Path(tmp)/domain/"dev.json").write_text("[]")
        for n in [63, 64, 65, 127, 128, 129, 192]:
            rows = [dict(messages=[dict(message=str(i))]) for i in range(n)]
            (Path(tmp)/"film/dev.json").write_text(json.dumps(rows))
            values = []
            for fn in [mid_rows, scope["mid_rows"]]:
                docs = [s for k,s in fn(Path(tmp), True, set()) if k == "long"]
                values.append(len(docs))
            assert "\n\n".join(docs) == "\n\n".join(map(str,range(n//64*64)))
            results[n] = values
    return results


def cli():
    opts = ["--sft-dataset-path=a","--verifiable-task-dir=b","--reasoning-corpus=c"]
    results = []
    for flags in (opts[:2], opts[1:], opts[::2], opts, [opts[0], "--loss-mode=token_weighted"]):
        proc = subprocess.run([sys.executable, "-m", "scripts.chat_sft", "--device-type=cpu", *flags],
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode != 0
        results.append([flags,proc.stderr.splitlines()[-1]])
    return results


def data():
    tok = RustBPETokenizer.from_directory(BPE)
    result = dict(vocab=tok.get_vocab_size())
    rules = {"max_replacement_ratio":0,"max_control_ratio":0}
    hashes = []
    for split in ("train","val"):
        file = pq.ParquetFile(LCCC/split/"part-00000.parquet")
        batch = next(file.iter_batches(batch_size=10000, columns=["text","turns"])).to_pylist()
        text = [x["text"] for x in batch]
        turns = [x["turns"] for x in batch]
        ids = [normalized_hash(t) for t in text]
        hashes.append(set(ids))
        lengths = [len(tok.encode(t)) for t in text]
        result[split] = dict(n=len(text), repeats=len(ids)-len(set(ids)),
            replacement_or_control=sum(bool(evaluate_quality(t,rules)) for t in text),
            empty_turn=sum(any(not t.strip() for t in r) for r in turns),
            adjacent_equal=sum(any(a==b for a,b in zip(r,r[1:])) for r in turns),
            odd_turns=sum(len(r)%2 for r in turns),
            long4096=sum(n>=4096 for n in lengths), max_tokens=max(lengths))
        if split == "train":
            rows,_ = tasks.generate_split("train", 1000, 42)
            sources = {"lccc":[[dict(role=("user","assistant")[j%2],content=t) for j,t in enumerate(turn[:2])]
                               for turn in turns if len(turn)>=2 and all(t.strip() for t in turn[:2])][:1000]}
            for row in rows:
                sources.setdefault(row["task"],[]).append(row["messages"])
            result["targets"]={name:sum(sum(tok.render_conversation(dict(messages=m))[1]) for m in messages)
                               for name,messages in sources.items() if len(messages)==1000}
    result["train_val_overlap"] = len(hashes[0]&hashes[1])
    with ARCHIVE.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==SHA
    with zipfile.ZipFile(ARCHIVE) as z:
        for task in ["passage_retrieval_zh","multifieldqa_zh","dureader","vcsum","lsht"]:
            lengths = sorted(len(tok.encode(json.loads(line)["context"])) for line in z.open("data/"+task+".jsonl"))
            result[task] = dict(n=len(lengths), median=lengths[len(lengths)//2], maximum=max(lengths),
                                coverage={n:sum(l>=n for l in lengths) for n in (2048,4096,8192,12288,32768)})
    return result


if __name__ == "__main__":
    for check in (shortcut, boundary, data, cli):
        print(json.dumps({check.__name__:check()},ensure_ascii=False),flush=True)
