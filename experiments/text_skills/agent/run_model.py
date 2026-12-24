"""Run the local native nanochat model in the closed in-memory ticket environment."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

if __package__:
    from .requirements_agent import CASES, run
else:
    from requirements_agent import CASES, run


class ContextExhausted(Exception):
    pass


class Greedy:
    def __init__(self, model, tokenizer, cap):
        from nanochat.engine import Engine
        self.model, self.tok, self.cap = model, tokenizer, cap
        self.engine = Engine(model, tokenizer)
        self.end = tokenizer.encode_special("<|assistant_end|>")
        self.special = {tokenizer.encode_special(s) for s in tokenizer.get_special_tokens()}
        self.turns = []

    def __call__(self, messages):
        prefix = self.tok.render_for_completion(
            {"messages":messages + [{"role":"assistant","content":""}]})
        room = self.model.context_policy.runtime_max_len - len(prefix)
        if room < 2:
            raise ContextExhausted()
        limit = min(self.cap,room)
        record = {"prompt_tokens":len(prefix), "generated_tokens":0, "stop":"length"}
        self.turns.append(record)
        tokens = []
        for step in self.engine.generate_steps(prefix, max_tokens=limit, temperature=0.0,
                                               enable_tools=False):
            token = step.token_ids[0]
            record["generated_tokens"] += 1
            if token == self.end:
                text = self.tok.decode(tokens)
                if "\ufffd" in text:
                    record["stop"]="invalid_text"
                    return ""
                record["stop"]="assistant_end"
                return text
            if token in self.special:
                record["stop"]="unexpected_special"
                return ""
            tokens.append(token)
        # A truncated JSON object cannot be used as an action, even if parsable.
        return ""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",type=Path,required=True)
    p.add_argument("--source-step",type=int,required=True)
    p.add_argument("--case",choices=sorted(CASES),required=True)
    p.add_argument("--max-new",type=int,default=192)
    p.add_argument("--budget",type=int,default=9)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    if not 1<=args.budget<=32 or not 1<=args.max_new<=512 or args.source_step<0:
        p.error("budget must be 1..32, max-new 1..512 and source-step nonnegative")
    if not (args.source_dir/f"meta_{args.source_step:06d}.json").is_file():
        p.error("expected native checkpoint directory with matching metadata")
    os.environ["NANOCHAT_OFFLINE"]="1"
    sys.path.insert(0,str(Path.cwd()))
    import torch
    from nanochat.checkpoint_manager import build_model
    with contextlib.redirect_stdout(sys.stderr):
        model,tok,meta = build_model(args.source_dir,args.source_step,
            torch.device(args.device),"eval",attention_backend="sdpa")
    model.eval()
    policy=Greedy(model,tok,args.max_new)
    with torch.inference_mode():
        try:
            result=run(CASES[args.case],policy,budget=args.budget)
        except ContextExhausted:
            result={"passed":False,"reason":"context_exhausted","prd":None}
        else:
            result.pop("messages")
            result["reason"]="accepted" if result["passed"] else "action_budget"
    result.update(case=args.case,checkpoint=meta.get("checkpoint_id"),
                  step=args.source_step,device=args.device,turns=policy.turns)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
