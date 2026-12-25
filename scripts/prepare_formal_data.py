"""Stage local Base, dialogue and seven CPT sources without importing test data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from scripts.reasoning_curriculum import tasks
from nanochat.training_routes.admission import prompt_key


def stream_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024*1024), b""):
        digest.update(chunk)
    return digest.digest()


def stage_parquet(source, dest, dialogue=False):
    counts = {}
    for split in ("train","val"):
        names = (sorted((source/split).glob("*.parquet")) if dialogue else
                 sorted(source.glob("*.parquet"))[slice(None,-1) if split=="train" else slice(-1,None)])
        if not names:
            raise ValueError(f"Missing {split} in {source}")
        (dest/split).mkdir(parents=True)
        counts[split] = 0
        for file in names:
            with pq.ParquetFile(file) as shard:
                required = {"text","turns"} if dialogue else {"text"}
                if not required <= set(shard.schema_arrow.names) or not shard.metadata.num_rows:
                    raise ValueError(f"Invalid source {file}")
                counts[split] += shard.metadata.num_rows
            out = dest/split/file.name
            shutil.copyfile(file,out)
    return counts


def mid_rows(kd, dev, seen):
    def dialogues():
        for topic in ("film","music","travel"):
            path = kd/topic/("dev.json" if dev else "train.json")
            for row in json.loads(path.read_bytes()):
                doc = "\n".join(m["message"].strip() for m in row["messages"])
                if doc and doc not in seen:
                    seen.add(doc)
                    yield doc
    docs = list(dialogues())
    for text in docs:
        yield "knowledge",text
    group_size = 64
    for end in range(group_size, len(docs) + 1, group_size):
        yield "long", "\n\n".join(docs[end-group_size:end])
    for j in range(128 if dev else 2048):
        i = j + (7000000 if dev else 6000000)
        math,science,logic,evidence = tasks(i)
        def solve(r):
            return r["prompt"]+"\n"+r["answer"]
        yield "math",solve(math)
        yield "logic",solve(logic)
        yield "instructions",solve(evidence)
        yield "base",solve(science)
        yield "fusion",solve(math)+"\n"+solve(logic)+"\n"+solve(science)
        a,b = divmod(i,37)
        yield "code", (f"def quotient_{i}(x):\n    return divmod(x, 37)\n\n"
                       f"assert quotient_{i}({i}) == ({a}, {b})\n")


def prepare(root, base, dialogue, kd):
    from contextlib import ExitStack
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        tmp = Path(directory)
        summary = {}
        for name,source in (("base",base),("dialogue",dialogue)):
            target = root/name
            if target.exists():
                # Reuse only byte-identical already staged files.
                for split in ("train","val"):
                    names = sorted((target/split).glob("*.parquet"))
                    sources = (sorted((source/split).glob("*.parquet")) if name=="dialogue" else
                               sorted(source.glob("*.parquet"))[slice(None,-1) if split=="train" else slice(-1,None)])
                    if not names or [p.name for p in names] != [p.name for p in sources]:
                        raise ValueError(f"Incomplete existing {target}")
                    for file in names:
                        original = source/split/file.name if name=="dialogue" else source/file.name
                        with file.open("rb") as current, original.open("rb") as src:
                            matches = stream_digest(current) == stream_digest(src)
                        if not matches:
                            raise ValueError(f"Existing shard differs from source {file}")
                summary[name] = {s:sum(pq.read_metadata(f).num_rows for f in (target/s).glob("*.parquet"))
                                 for s in ("train","val")}
            else:
                summary[name] = stage_parquet(source,tmp/name,name=="dialogue")
        held, dialogues = set(), set()
        mid = tmp/"mid"
        mid.mkdir()
        with ExitStack() as stack:
            streams = {}
            for dev in (True,False):
                for name,text in mid_rows(kd,dev,dialogues):
                    key = prompt_key(text)
                    if key in held:
                        continue
                    held.add(key)
                    filename = name + ("_val" if dev else "") + ".jsonl"
                    if filename not in streams:
                        streams[filename] = stack.enter_context((mid/filename).open("x",encoding="utf8"))
                    print(json.dumps({"text":text},ensure_ascii=False),file=streams[filename])
                    summary[filename] = summary.get(filename,0)+1
        if len(streams)!=16:
            raise ValueError("Incomplete CPT splits")
        if (root/"mid").exists():
            existing = root/"mid"
            if (sorted(p.name for p in existing.iterdir()) != sorted(streams) or
                    any((existing/key).read_bytes() != (mid/key).read_bytes() for key in streams)):
                raise ValueError("Existing mid-training data differ from generated splits")
        for name in ("base","dialogue","mid"):
            if (tmp/name).exists():
                if (root/name).exists():
                    continue
                (tmp/name).rename(root/name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data"))
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--dialogue",type=Path,required=True)
    parser.add_argument("--kdconv",type=Path,required=True)
    a = parser.parse_args()
    print(json.dumps(prepare(a.root,a.base,a.dialogue,a.kdconv),indent=2))
