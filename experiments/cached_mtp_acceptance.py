"""Compare both Engine paths on the same reloaded checkpoint and held-out requests."""
from dataclasses import replace
import json
from pathlib import Path
import random
import statistics
import time

import torch
from experiments.tool_call import action
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import Engine
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config


def main():
    torch.manual_seed(917)
    source = Path("outputs/tool_call_v1")
    out = Path("outputs/cached-mtp-acceptance")
    out.mkdir(exist_ok=True)
    device = torch.device("cuda")
    original,tok,meta = build_model(source/"sft",600,device,"eval")
    cfg = replace(original.config,mtp_attention=True)
    model = GPT(cfg).to(device)
    model.init_weights()
    missing,unexpected = model.load_state_dict(original.state_dict(),strict=False)
    if unexpected or not missing or any(not k.startswith("mtp_layer.") for k in missing):
        raise ValueError("Unexpected parent checkpoint geometry")
    del original
    model.configure_attention_backend(device,"sdpa")
    model.requires_grad_(False)
    model.mtp_layer.requires_grad_(True)
    opt = torch.optim.AdamW(model.mtp_layer.parameters(),lr=.001)
    pairs = [json.loads(s) for s in (source/"training_pairs.jsonl").read_bytes().splitlines()]
    rng = random.Random(917)
    for _ in range(96):
        row = rng.choice(pairs)
        ids,_ = tok.render_conversation(dict(messages=[
            dict(role="user",content=row["prompt"]),dict(role="assistant",content=action(**row["positive"]))]))
        ids = torch.tensor([ids],device=device)
        loss = model(ids[:,:-1],targets=ids[:,1:],loss_reduction="sum",mtp_depth=1,
                     mtp_bos=tok.get_bos_token_id())/(ids.size(1)-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_checkpoint(out/"checkpoint",96,model.state_dict(),None,
                    dict(**bind_model_config(cfg),step=96,source_checkpoint_id=meta["checkpoint_id"]),tokenizer=tok)
    del model,opt
    model,tok,meta = build_model(out/"checkpoint",96,device,"eval")
    engine = Engine(model,tok)
    prompts = [c[1] for c in json.loads((source/"suite.json").read_bytes())["cases"][:24]]
    def request(prompt,speculative):
        ids = tok.render_for_completion(dict(messages=[dict(role="user",content=prompt),
                                                        dict(role="assistant",content="")]))
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = list(engine.generate_steps(ids,max_tokens=80,temperature=0,enable_tools=False,
                                            speculative=speculative))
        torch.cuda.synchronize()
        return result,time.perf_counter()-start
    for mode in (False,True):
        request(prompts[0],mode)
    rows = []
    for i,prompt in enumerate(prompts):
        durations = {False:[], True:[]}
        for repeat in range(3):
            outputs = {}
            for mode in ((True,False) if (i+repeat)%2 else (False,True)):
                outputs[mode],duration = request(prompt,mode)
                durations[mode].append(duration)
            if outputs[True]!=outputs[False]:
                raise ValueError(f"Engine mismatch on held-out case {i}")
        rows.append(dict(case=i,tokens=len(outputs[False]),finish=outputs[False][-1].finish_reason[0],
                         ordinary_seconds=statistics.median(durations[False]),
                         mtp_seconds=statistics.median(durations[True])))
    tokens = sum(row["tokens"] for row in rows)
    rates = {k:tokens/sum(row[k+"_seconds"] for row in rows) for k in ("ordinary","mtp")}
    report = dict(checkpoint_id=meta["checkpoint_id"],gpu=torch.cuda.get_device_name(),cases=rows,
                  identical_steps=True,generated_tokens=tokens,tokens_per_second=rates,
                  speedup=rates["mtp"]/rates["ordinary"])
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(rates,report["speedup"])


if __name__=="__main__":
    main()
