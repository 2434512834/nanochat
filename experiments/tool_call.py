"""Paired SFT / hard-negative experiment for natural-language tool calls."""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import random
from collections import defaultdict

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
import torch.nn.functional as F

from experiments.stats_cold_start import encode, evaluate, stats_case
from experiments.tool_cold_start import action, example
from nanochat.agent.session import Session
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.rewards import structured
from scripts.kd_generate import InvalidAnswer, generate


OPS = ("mean", "median", "sum", "max")
WORDS = {"mean": ("平均值", "均值"), "median": ("中位数", "中间值"),
         "sum": ("总和", "合计"), "max": ("最大值", "最高值")}
PATHS = ("a.csv", "v.csv", "data.csv", "sales.csv", "m.csv", "p.csv")
COLS = ("x", "y", "price", "score", "n", "value")
SOURCE = Path("outputs/stats_cold_start_varied/checkpoint")


def record(key, variant, k):
    path, col, op = key
    word = WORDS[op][variant % 2]
    prompt = (f"计算 {path} 中 {col} 列的{word}。", f"求 {path} 中 {col} 列的{word}。",
              f"Find {op} of {col} in {path}.", f"找{word}：文件 {path}，列 {col}。")[variant % 4]
    fields = dict(tool="stats", path=path, column=col, operation=op)
    expected = dict(mean=k+2, median=k, sum=3*k+6, max=k+7)[op]
    csv = f"extra,{col}\n100,{k+7}\n200,{k-1}\n300,{k}\n"
    env = dict(interactive=True, tools=["read","stats"], max_steps=2,
               files={path: csv, "unused.csv": csv.replace(str(k+7), "99", 1)},
               goal=dict(required=["stats"], answer=expected))
    return prompt, env, fields


def suite():
    rng = random.Random(894)
    keys = list(itertools.product(PATHS, COLS, OPS))
    rng.shuffle(keys)
    hold = [key for op in OPS for key in [k for k in keys if k[2] == op and k[:2] != ("v.csv","y")][:4]]
    train = [k for k in keys if k not in hold and k[:2] != ("v.csv","y")]
    seen_cases = [("combination", *record(k, i, 2+i%7)) for i, k in enumerate(hold)]
    unseen = [("new_names", *record((p+".csv", c, OPS[i%4]), i, 2+i%7))
              for i, (p,c) in enumerate(zip(("tally","u","market","rank","box","line","z","report"),
                                              ("cost","q","points","age","qty","height","w","counted")))]
    regression = json.loads(Path("outputs/stats_cold_start_varied/comparison.json").read_text())["cases"]
    return train, seen_cases + unseen + regression


def alternatives(target):
    path = next(p for p in PATHS if p != target["path"])
    col = next(c for c in COLS if c != target["column"])
    op = OPS[(OPS.index(target["operation"])+1)%4]
    return [target | update for update in (dict(path=path), dict(column=col), dict(operation=op),
                                             dict(path=path,column=col,operation=op))]


def call_ids(tok, prompt, fields):
    messages = [dict(role="user", content=prompt), dict(role="assistant", content=action(**fields))]
    return tok.render_conversation(dict(messages=messages))[0]


def training_pairs(keys, rng=None):
    if rng is None:
        rng = random.Random(324)
    for i,key in enumerate(keys):
        prompt, env, positive = record(key, i, rng.randrange(2,9))
        yield dict(prompt=prompt, environment=env, positive=positive,
                   negatives=dict(zip(("file","column","operation","multiple"),alternatives(positive))))


def divergence(a, b):
    return next(i for i,(x,y) in enumerate(zip(a,b)) if x != y)


def build_examples(tok, keys, full_pairs=False):
    rng = random.Random(324)
    examples = []
    for pair in training_pairs(keys, rng):
        prompt, env, fields = pair["prompt"], pair["environment"], pair["positive"]
        xs, ys = encode(tok, prompt, env, fields)
        ids = call_ids(tok, prompt, fields)
        contrasts = []
        for other in pair["negatives"].values():
            alt = call_ids(tok, prompt, other)
            pos = divergence(ids, alt)
            assert xs[pos] == ids[pos] and ys[pos-1] == ids[pos]
            if full_pairs:
                contrasts.append((pos-1, ids[pos:], alt[pos:]))
            else:
                contrasts.append((pos-1, ids[pos], alt[pos]))
        examples.append((xs, ys, contrasts))
    # Rehearse previously supported calls. Neither regression tasks nor new test names enter training.
    for i in range(96):
        ch = "abcdefgh"[i%8]
        j = (i%8 + (1,2,4,5,6,7)[(i//8)%6])%8
        x,y = example(tok, f"{ch}{j}", rng.randrange(10))
        examples.append((x,y,[]))
        p, c = f"{ch}{j}.csv", f"{ch}{j}"
        prompt, env = stats_case(p, c, rng.randrange(10), rng, bool(i%2), True)
        x,y = encode(tok, prompt, env, dict(tool="stats", path=p, column=c))
        examples.append((x,y,[]))
    return examples


def train(model, examples, steps, contrast, full_pairs=False):
    model.train()
    rng = random.Random(321)
    opt = mixed_optimizer(model, lr=0.00035)
    for step in range(steps):
        batch = rng.sample(examples, 10)
        width = max(len(x) for x,y,c in batch)
        x = torch.tensor([x+[0]*(width-len(x)) for x,y,c in batch])
        y = torch.tensor([y+[-1]*(width-len(y)) for x,y,c in batch])
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=-1)
        pairs = [(i, *item) for i,(_,_,items) in enumerate(batch) for item in items]
        if full_pairs and pairs:
            # Compare the complete divergent continuations, including EOS.
            selected = [(i, *items[(step+i) % len(items)]) for i,(_,_,items) in enumerate(batch) if items]
            sequences = [batch[i][0][:t+1]+bad[:-1] for i,t,good,bad in selected]
            width = max(map(len,sequences))
            alt_x = torch.tensor([seq+[0]*(width-len(seq)) for seq in sequences])
            alt_logits = model(alt_x)
            margins = []
            for j,(i,t,good,bad) in enumerate(selected):
                positive = -F.cross_entropy(logits[i,t:t+len(good)], torch.tensor(good))
                negative = -F.cross_entropy(alt_logits[j,t:t+len(bad)], torch.tensor(bad))
                margins.append(negative - positive)
            loss = loss + 0.25 * F.softplus(1 + torch.stack(margins)).mean()
        elif contrast and pairs:
            b,t,good,bad = torch.tensor(pairs).T
            loss = loss + 0.25 * F.softplus(1 + logits[b,t,bad] - logits[b,t,good]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if (step+1)%200 == 0:
            print("contrast", contrast, "update", step+1, flush=True)


@torch.no_grad()
def diagnostics(model, tok, cases):
    rows = evaluate(model, tok, cases, 80)
    for row in rows:
        _, prompt, env, fields = cases[row["index"]]
        first = None
        try:
            parsed = structured(row["trace"][0].get("reply",""))
            if isinstance(parsed, dict):
                first = parsed
        except (TypeError, ValueError, RecursionError):
            pass
        row["json_object"] = first is not None
        row["exact_call"] = first == fields
        if row["attempt"] or "operation" not in fields:
            continue
        # Contrast candidate actions with other arguments fixed; ties receive no credit.
        choices = dict(operation=OPS, path=(*PATHS,fields["path"]), column=(*COLS,fields["column"]))
        row["conditional"] = {}
        for field, vals in choices.items():
            scores = {}
            for val in dict.fromkeys(vals):
                messages = [dict(role="user",content=prompt),dict(role="assistant",content=action(**(fields|{field:val})))]
                ids, mask = tok.render_conversation(dict(messages=messages))
                x = torch.tensor(ids[:-1])[None]
                logp = model(x)[0].log_softmax(-1)
                scores[val] = logp[torch.arange(len(x[0])), torch.tensor(ids[1:])][torch.tensor(mask[1:]).bool()].mean().item()
            gold = fields[field]
            row["conditional"][field] = scores[gold] > max(s for v,s in scores.items() if v != gold)
        sess = Session(env)
        call = action(**fields)
        obs = sess.step(call)
        history = [dict(role="user",content=prompt),dict(role="assistant",content=call),dict(role="user",content=obs)]
        try:
            sess.step(generate(model,tok,history,80))
        except InvalidAnswer:
            pass
        row["given_call_passed"] = sess.passed
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--full-pair-arm", action="store_true", help="Add full-sequence ranking to an existing paired run")
    ap.add_argument("--evaluate", type=Path, help="Evaluate a checkpoint using the frozen suite in --out")
    ap.add_argument("--checkpoint-step", type=int)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--summarize", action="store_true", help="Aggregate saved attempts without loading a model")
    ap.add_argument("--export-pairs", action="store_true", help="Export the supervised calls and labeled alternatives")
    args = ap.parse_args()
    if args.export_pairs:
        keys = json.loads((args.out/"suite.json").read_text())["train_keys"]
        with (args.out/"training_pairs.jsonl").open("x",encoding="utf-8") as stream:
            for pair in training_pairs(keys):
                stream.write(json.dumps(pair,ensure_ascii=False)+"\n")
        return
    if args.summarize:
        summary = {}
        for arm in ("parent","sft","contrast","full_pair"):
            rows = json.loads((args.out/(arm+".json")).read_text())["rows"]
            buckets = defaultdict(list)
            for row in rows:
                try:
                    parsed = structured(row["trace"][0].get("reply", ""))
                except (TypeError, ValueError, RecursionError):
                    parsed = None
                row["json_object"] = isinstance(parsed, dict)
                target = row["target"]
                row["schema_valid"] = (isinstance(parsed, dict) and set(parsed) == set(target)
                                       and all(isinstance(v,str) for v in parsed.values()))
                row["arguments_exact"] = (isinstance(parsed, dict) and
                                          {k:v for k,v in parsed.items() if k!="tool"} ==
                                          {k:v for k,v in target.items() if k!="tool"})
                mode = "sampled" if row["attempt"] else "greedy"
                buckets[(row["group"], mode)].append(row)
                if row["group"] in ("combination", "new_names"):
                    buckets[("tool_call_stats", mode)].append(row)
                if row["group"] in ("stats", "fresh"):
                    buckets[("previous_stats", mode)].append(row)
            summary[arm] = {}
            for (group, mode), items in buckets.items():
                counters = {}
                for metric in ("json_object","schema_valid","tool","path","column","operation","arguments_exact",
                               "exact_call","given_call_passed","passed"):
                    observed = [r[metric] for r in items if metric in r]
                    if observed:
                        counters[metric] = [sum(observed), len(observed)]
                for field in ("operation","path","column"):
                    observed = [r["conditional"][field] for r in items if "conditional" in r]
                    if observed:
                        counters["choose_"+field] = [sum(observed),len(observed)]
                summary[arm][group+"_"+mode] = counters
        (args.out/"summary.json").write_text(json.dumps(summary, indent=2))
        return
    if args.evaluate:
        if args.checkpoint_step is None or args.report is None:
            ap.error("--evaluate requires --checkpoint-step and --report")
        spec = json.loads((args.out/"suite.json").read_text())
        torch.set_num_threads(2)
        model,tok,meta = build_model(args.evaluate,args.checkpoint_step,torch.device("cpu"),"eval")
        rows = diagnostics(model,tok,spec["cases"])
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(dict(checkpoint_id=meta["checkpoint_id"], rows=rows),stream,ensure_ascii=False,indent=2)
        return
    args.out.mkdir(parents=True, exist_ok=args.full_pair_arm)
    torch.set_num_threads(2)
    keys,cases = suite()
    spec = dict(seed=894, steps=args.steps, train_keys=keys, cases=cases, sample_temperature=.8,
                sampled_attempts=4, reply_budget=80)
    suite_path = args.out/"suite.json"
    suite_text = json.dumps(spec, ensure_ascii=False, indent=2)
    if args.full_pair_arm:
        if suite_path.read_text() != suite_text:
            raise ValueError("Paired training requires the same frozen suite and update budget")
    else:
        suite_path.write_text(suite_text)
    for arm in (("full_pair",) if args.full_pair_arm else ("parent","sft","contrast")):
        torch.manual_seed(321)
        model,tok,meta = build_model(SOURCE,2400,torch.device("cpu"),"eval")
        if arm != "parent":
            examples = build_examples(tok, keys, arm=="full_pair")
            assert max(len(x) for x,y,c in examples) <= model.config.sequence_len
            train(model, examples, args.steps, arm!="sft", arm=="full_pair")
            dest = args.out/arm
            save_checkpoint(dest,args.steps,model.state_dict(),None,
                            dict(step=args.steps,phase="tool_call_"+arm,model_config=asdict(model.config),
                                 source_checkpoint_id=meta["checkpoint_id"]),tokenizer=tok)
            model,tok,meta = build_model(dest,args.steps,torch.device("cpu"),"eval")
        rows = diagnostics(model,tok,cases)
        (args.out/(arm+".json")).write_text(json.dumps(dict(checkpoint_id=meta["checkpoint_id"],rows=rows),
                                                         ensure_ascii=False,indent=2))
        print("completed", arm, flush=True)


if __name__ == "__main__":
    main()
