"""Continue the one-digit GPT with disjoint unordered two-digit pairs."""
import argparse
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from experiments.arithmetic.common.dataset import write_json, write_jsonl
from experiments.arithmetic.common.model import build_model, load_state, save_state
from experiments.arithmetic.common.tokenizer import encode_prompt, load_tokenizer, special_ids
from experiments.arithmetic.common.training import optimizer, update
from experiments.arithmetic.addition_4060 import generate


def split(worked=False):
    groups = [(a,b) for a in range(10,100) for b in range(a,100)]
    random.Random(42).shuffle(groups)
    train, val = [], []
    for i, (a,b) in enumerate(groups):
        for x,y in ([(a,b),(b,a)] if a != b else [(a,b)]):
            row = dict(prompt=f"{x}+{y}=", answer=str(x+y))
            if worked and i >= 410:
                ones = x%10+y%10
                carry = ones//10
                row["target"] = (f"{x%10}+{y%10}={ones};"
                                 f"{x//10}+{y//10}+{carry}={x//10+y//10+carry};{x+y}")
            (val if i < 410 else train).append(row)
    return train, val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="dev-ignore/4060/addition-iqkc37_l/model.pt")
    p.add_argument("--tokenizer", default="dev-ignore/4060/regular/tokenizer")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--load")
    p.add_argument("--worked", action="store_true")
    p.add_argument("--prompt")
    args = p.parse_args()
    torch.manual_seed(123)
    state = load_state(args.load or args.init)
    tok = load_tokenizer(args.tokenizer, state["sha256"])
    bos, eos = special_ids(tok)
    worked = state.get("worked",False) if args.load else args.worked
    if worked:
        state["config"]["sequence_len"] = 32
    limit = 21 if worked else 4
    model = build_model(state["config"], weights=state["model"])
    def prompt(s):
        return encode_prompt(tok, s, bos)
    if args.prompt:
        print(generate(model,torch.tensor([prompt(args.prompt)],device="cuda"),tok,eos,limit))
        return
    train, val = split(worked)
    out = Path(tempfile.mkdtemp(prefix="two-digit-",dir="dev-ignore/4060"))
    print(out, len(train), len(val), flush=True)
    for name, rows in (("train",train),("val",val)):
        write_jsonl(out/f"{name}.jsonl", rows)

    def evaluate(rows, name):
        groups = defaultdict(list)
        for row in rows:
            groups[len(prompt(row["prompt"]))].append(row)
        results = []
        for group in groups.values():
            for start in range(0,len(group),256):
                batch = group[start:start+256]
                x = torch.tensor([prompt(r["prompt"]) for r in batch],device="cuda")
                for r,y in zip(batch,generate(model,x,tok,eos,limit),strict=True):
                    answer = y["output"].split(";")[-1] if worked else y["output"]
                    results.append(r | y | dict(correct=y["ended"] and answer==r["answer"]))
        write_json(out/f"{name}_predictions.json", results, indent=2)
        return sum(r["correct"] for r in results)

    if args.load:
        print("val",evaluate(val,"val"),"train",evaluate(train,"train"))
        return
    seqs, targets = [], []
    for row in train:
        x = prompt(row["prompt"])
        y = tok.encode(row.get("target",row["answer"]))+[eos]
        seqs.append(torch.tensor(x+y[:-1]))
        targets.append(torch.tensor([-1]*(len(x)-1)+y))
    pad = torch.nn.utils.rnn.pad_sequence
    inputs = pad(seqs,batch_first=True).cuda()
    labels = pad(targets,batch_first=True,padding_value=-1).cuda()
    opt, sched = optimizer(model, lr=0.001, steps=args.steps, eta_min=0.0001)
    best = -1
    for step in range(args.steps+1):
        if step%250==0 or step==args.steps:
            score = evaluate(val,"val")
            print(step,score,"/",len(val),flush=True)
            with (out/"log.jsonl").open("a") as f:
                print(json.dumps(dict(step=step,correct=score,total=len(val))),file=f)
            if score>best:
                best = score
                save_state(out/"model.pt", dict(config=state["config"],sha256=state["sha256"],
                                step=step,worked=worked,model=model.state_dict()))
                (out/"val_predictions.json").replace(out/"best_predictions.json")
            if step==args.steps or score==len(val):
                break
        model.train()
        idx = torch.randint(len(train),(128,),device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = model(inputs[idx],targets=labels[idx])
        update(model, opt, loss, scheduler=sched)


if __name__=="__main__":
    main()
