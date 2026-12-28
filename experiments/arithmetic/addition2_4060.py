"""Continue the one-digit GPT with disjoint unordered two-digit pairs."""
import argparse
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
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
    state = torch.load(args.load or args.init, map_location="cpu", weights_only=True)
    tok = RustBPETokenizer.from_directory(args.tokenizer, expected_sha256=state["sha256"])
    bos, eos = tok.get_bos_token_id(), tok.encode_special("<|assistant_end|>")
    worked = state.get("worked",False) if args.load else args.worked
    if worked:
        state["config"]["sequence_len"] = 32
    limit = 21 if worked else 4
    model = GPT(GPTConfig(**state["config"])).cuda()
    model.init_weights()
    model.load_state_dict(state["model"])
    def prompt(s):
        return [bos]+tok.encode(s)
    if args.prompt:
        print(generate(model,torch.tensor([prompt(args.prompt)],device="cuda"),tok,eos,limit))
        return
    train, val = split(worked)
    out = Path(tempfile.mkdtemp(prefix="two-digit-",dir="dev-ignore/4060"))
    print(out, len(train), len(val), flush=True)
    for name, rows in (("train",train),("val",val)):
        (out/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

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
        (out/f"{name}_predictions.json").write_text(json.dumps(results,indent=2))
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
    opt = mixed_optimizer(model, lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=0.0001)
    best = -1
    for step in range(args.steps+1):
        if step%250==0 or step==args.steps:
            score = evaluate(val,"val")
            print(step,score,"/",len(val),flush=True)
            with (out/"log.jsonl").open("a") as f:
                print(json.dumps(dict(step=step,correct=score,total=len(val))),file=f)
            if score>best:
                best = score
                torch.save(dict(config=state["config"],sha256=state["sha256"],
                                step=step,worked=worked,model=model.state_dict()),out/"model.pt")
                (out/"val_predictions.json").replace(out/"best_predictions.json")
            if step==args.steps or score==len(val):
                break
        model.train()
        idx = torch.randint(len(train),(128,),device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = model(inputs[idx],targets=labels[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()


if __name__=="__main__":
    main()
