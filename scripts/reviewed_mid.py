"""Extend CPT training splits with reviewed OASST2 root replies. Keep validation unchanged."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from nanochat.training_routes.admission import prompt_key


def rows(source, split):
    columns = ["message_id", "parent_id", "role", "text", "review_result", "deleted",
               "synthetic", "labels", "rank", "lang", "message_tree_id"]
    files = sorted(source.glob(split+"-*.parquet"))
    if not files:
        raise ValueError(f"Missing {split} shards")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(columns=columns, batch_size=2048):
            yield from batch.to_pylist()


def approved(row):
    labels = row["labels"] or {}
    scores = dict(zip(labels.get("name", []), labels.get("value", [])))
    return (row["review_result"] and not row["deleted"] and row["synthetic"] is False
            and row["lang"] in ("en","zh") and scores.get("quality",0) >= .625
            and all(scores.get(k,1) == 0 for k in ("spam","pii","not_appropriate"))
            and (row["role"]=="prompter" or scores.get("fails_task",1)==0)
            and 20 <= len(row["text"]) <= 16000)


def category(question, reply):
    if "~~~" in reply or chr(96)*3 in reply:
        return "code"
    if re.search(r"\b(equation|solve|calculate|integral|derivative|algebra|probability)\b|求解|计算|方程",question,re.I):
        return "math"
    if re.search(r"\b(logic|deduce|premise|riddle|puzzle|syllogism)\b|逻辑|推断",question,re.I):
        return "logic"
    return "instructions"


def specialist_rows(root, held):
    from scripts.prepare_formal_data import stream_digest
    math = root/"math_corpora/prm800k/base_human_accepted_v1"
    manifest = json.loads((math/"manifest.json").read_bytes())
    for split, filename in (("val","shard_06542.parquet"), ("train","shard_00000.parquet")):
        file = math/filename
        with file.open("rb") as stream:
            if stream_digest(stream).hex() != manifest[split]["sha256"]:
                raise ValueError("Reviewed math shard changed")
        for row in pq.ParquetFile(file).read(columns=["text"]).to_pylist():
            question, reply = row["text"].removeprefix("Question:\n").split("\nReasoning:\n",1)
            if split == "val":
                held.add(prompt_key(question))
            else:
                yield "math",question,reply
    for subject, name in (("coding","code"), ("reasoning","logic")):
        source = root/"datasets/smoltalk-chinese"/(subject+".parquet")
        for batch in pq.ParquetFile(source).iter_batches(batch_size=512,columns=["score","conversations"]):
            for row in batch.to_pylist():
                turns = row["conversations"]
                if row["score"] != 5 or len(turns) < 2:
                    continue
                first, second = turns[:2]
                if first["role"]!="user" or second["role"]!="assistant":
                    continue
                q, a = first["content"].strip(), second["content"].strip()
                if not 12 <= len(q) <= 1000 or not 120 <= len(a) <= 3000:
                    continue
                if name=="code" and a.count(chr(96)*3)<2:
                    continue
                if name=="logic" and not re.search("推理|逻辑|推断|推导|假设|结论|推论|推测",q):
                    continue
                yield name,q,a


def augment(source, original, dest, specialist=None):
    held, trees = set(), set()
    for row in rows(source,"validation"):
        trees.add(row["message_tree_id"])
        held.add(prompt_key(row["text"]))
    for file in original.glob("*.jsonl"):
        for line in file.read_text().splitlines():
            text = json.loads(line)["text"]
            held.update((prompt_key(text), prompt_key(text.splitlines()[0])))
    prompts, counts = {}, Counter()
    replies = []
    for row in rows(source,"train"):
        if row["message_tree_id"] in trees or not approved(row):
            continue
        if row["role"]=="prompter" and row["parent_id"] is None:
            prompts[row["message_id"]] = row["text"].strip()
        elif row["role"]=="assistant" and row["rank"] == 0:
            replies.append((row["parent_id"],row["text"].strip()))
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"mid"
        shutil.copytree(original,out)
        for parent, reply in replies:
            question = prompts.get(parent)
            if not question or not reply:
                continue
            keys = {prompt_key(t) for t in (question,reply,question+"\n"+reply)}
            if held & keys:
                continue
            held.update(keys)
            name = category(question,reply)
            with (out/(name+".jsonl")).open("a",encoding="utf8") as stream:
                print(json.dumps(dict(text=question+"\n"+reply),ensure_ascii=False),file=stream)
            counts[name] += 1
        if specialist:
            from contextlib import ExitStack
            with ExitStack() as stack:
                streams = {key:stack.enter_context((out/(key+".jsonl")).open("a",encoding="utf8"))
                           for key in ("math","code","logic")}
                for name,question,reply in specialist_rows(specialist,held):
                    text = question+"\n"+reply
                    keys = {prompt_key(t) for t in (question,reply,text)}
                    if held & keys:
                        continue
                    held.update(keys)
                    print(json.dumps(dict(text=text),ensure_ascii=False),file=streams[name])
                    counts["specialist_"+name] += 1
        if not counts:
            raise ValueError("No reviewed replies admitted")
        out.rename(dest)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--original",type=Path,default=Path("data/mid"))
    parser.add_argument("--output",type=Path,default=Path("data/mid_reviewed"))
    parser.add_argument("--specialist",type=Path)
    args = parser.parse_args()
    print(json.dumps(augment(args.source,args.original,args.output,args.specialist)))

