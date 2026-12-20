"""Measure verbatim identifier copying with paired substitutions and a fixed JSON prefix."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.rewards import structured
from scripts.kd_generate import InvalidAnswer, generate


# Each row has two familiar names and two distinct, character-length-matched substitutes.
PAIRS = [
    ("a", "x", "j", "k"), ("v", "x", "k", "l"), ("p", "n", "l", "o"),
    ("m", "y", "o", "r"), ("a", "n", "r", "t"), ("m", "x", "t", "j"),
    ("data", "score", "dota", "scare"), ("sales", "price", "siles", "prize"),
    ("sales", "value", "seles", "valve"), ("sales", "score", "sules", "shore"),
    ("v", "price", "i", "prime"), ("m", "value", "h", "valid"),
]


def make_cases(root):
    pairs = [json.loads(line)["positive"] for line in (root/"training_pairs.jsonl").read_text().splitlines()]
    seen = {(r["path"], r["column"]) for r in pairs if r["operation"] == "median"}
    previous = [row[3] for row in json.loads((root/"suite.json").read_text())["cases"]]
    known_paths = {r["path"] for r in pairs + previous}
    known_columns = {r["column"] for r in pairs + previous if "column" in r}
    cases = []
    for index, (old_path, old_col, new_path, new_col) in enumerate(PAIRS):
        assert (old_path+".csv", old_col) in seen
        assert new_path+".csv" not in known_paths and new_col not in known_columns
        assert len(old_path) == len(new_path) and len(old_col) == len(new_col)
        for group,p,c in (("seen",old_path,old_col), ("path",new_path,old_col),
                          ("column",old_path,new_col), ("both",new_path,new_col)):
            path = p+".csv"
            cases.append(dict(pair=index, group=group, path=path, column=c,
                              prompt=f"计算 {path} 中 {c} 列的中位数。"))
    return cases


def field_only(model, tok, case, field):
    messages = [dict(role="user",content=case["prompt"]), dict(role="assistant",content="")]
    prefix = tok.render_for_completion(dict(messages=messages))
    shell = '{"tool":"stats","path":"' if field == "path" else (
        '{"tool":"stats","path":' + json.dumps(case["path"]) + ',"column":"')
    ids = []
    stop = tok.encode_special("<|assistant_end|>")
    for token in model.generate(prefix + tok.encode(shell), 24, temperature=0):
        if token == stop:
            break
        ids.append(token)
        value = tok.decode(ids)
        if '"' in value:
            return value.split('"', 1)[0]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/tool_call_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = make_cases(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"suite.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    torch.set_num_threads(2)
    summary = {}
    for arm in ("sft","contrast"):
        model,tok,meta = build_model(args.root/arm,600,torch.device("cpu"),"eval")
        rows = []
        for case in cases:
            target = {k:case[k] for k in ("path","column")}
            fields = {k:field_only(model,tok,case,k) for k in target}
            for attempt in range(5):
                reply, obj = None, {}
                try:
                    reply = generate(model,tok,case["prompt"],80, temperature=.8 if attempt else 0,
                                     seed=7000+case["pair"]*10+attempt)
                    candidate = structured(reply)
                    if isinstance(candidate,dict):
                        obj = candidate
                except (InvalidAnswer,ValueError,RecursionError):
                    pass
                rows.append(dict(pair=case["pair"],group=case["group"],attempt=attempt,
                                 reply=reply, extracted=[obj.get(k) for k in target],
                                 path=obj.get("path")==target["path"], column=obj.get("column")==target["column"],
                                 exact=obj==dict(tool="stats", **target, operation="median"),
                                 **({"field_only":fields,"slot_path":fields["path"]==target["path"],
                                     "slot_column":fields["column"]==target["column"]} if not attempt else {})))
        counts = defaultdict(Counter)
        for row in rows:
            counter = counts[row["group"]+("_sampled" if row["attempt"] else "_greedy")]
            counter["n"] += 1
            for key in ("path","column","exact","slot_path","slot_column"):
                if key in row:
                    counter[key] += int(row[key])
        summary[arm] = counts
        (args.output/(arm+".json")).write_text(json.dumps(dict(checkpoint=meta["checkpoint_id"],rows=rows),
                                                          ensure_ascii=False,indent=2))
        print(arm, dict(counts), flush=True)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
