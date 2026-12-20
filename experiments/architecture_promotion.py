"""Paired next-byte pilots with a separate document split for promotion."""
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from nanochat.gpt import GPT, GPTConfig


OUT = Path("outputs/paired-posttrain")
VARIANTS = {"dense": {}, "bigram": {"ngram_buckets": 512},
            "moe": {"experts": 4, "expert_top_k": 1},
            "streams": {"residual_mode": "streams", "residual_streams": 4},
            "gdn_qsa": {"qsa_budget": 16}, "kda_dsa": {"attention_variant": "kda+dsa","sparse_budget": 16}}


def batches(docs, n, seed):
    rng = random.Random(seed)
    data = [text.encode() for text in docs if len(text.encode()) >= 65]
    result = []
    for _ in range(n):
        rows = []
        for _ in range(4):
            doc = rng.choice(data)
            start = rng.randrange(len(doc)-64)
            rows.append(list(doc[start:start+65]))
        result.append(torch.tensor(rows,device="cuda"))
    return result


def run(options,seed,train,dev,mtp_depth=0):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(sequence_len=64,vocab_size=256,n_layer=4,n_embd=64,
                          n_head=4,n_kv_head=4,compute_dtype="float32",**options)).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda","sdpa")
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch in train:
        opt.zero_grad(set_to_none=True)
        if mtp_depth:
            loss = model(batch[:,:-1],targets=batch[:,1:],loss_reduction="sum",
                         mtp_depth=mtp_depth,mtp_bos=-2) / batch[:,:-1].numel()
        else:
            loss = model(batch[:,:-1],targets=batch[:,1:])
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    model.eval()
    with torch.no_grad():
        bpb = torch.stack([model(b[:,:-1],targets=b[:,1:]) for b in dev]).mean().item()/math.log(2)
    if not math.isfinite(bpb):
        raise ValueError("Nonfinite validation result")
    return dict(bpb=bpb,tokens=len(train)*256,tokens_per_sec=len(train)*256/elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def main():
    source = Path("data/mid_reviewed/knowledge.jsonl")
    docs = sorted({json.loads(s)["text"] for s in source.read_bytes().splitlines()})
    random.Random(2026).shuffle(docs)
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  gate="BPB improves >= 1% on every seed, speed >= 25% of dense, peak memory <= 2x dense",
                  pilot={}, confirmation={}, promoted=[])
    options = dict(VARIANTS)
    for stage,seeds,steps,held in (("pilot",[41,83],40,docs[:240]),
                                   ("confirmation",[101,103,107],120,docs[240:480])):
        dev = batches(held,24,991)
        for seed in seeds:
            train = batches(docs[480:],steps,seed)
            measured = {}
            for name,params in options.items():
                measured[name] = run(params,seed,train,dev)
                print(stage,seed,name,measured[name],flush=True)
            report[stage][seed] = measured
        if stage=="pilot":
            passed = []
            for name in list(options)[1:]:
                if all(m[name]["bpb"] <= .99*m["dense"]["bpb"] and
                       m[name]["tokens_per_sec"] >= .25*m["dense"]["tokens_per_sec"] and
                       m[name]["peak_mib"] <= 2*m["dense"]["peak_mib"] for m in report[stage].values()):
                    passed.append(name)
            report["promoted"] = passed
            if not passed:
                break
            options = {name:VARIANTS[name] for name in ["dense"]+passed}
            compatible = []
            for name in sorted(passed,key=lambda n: sum(m[n]["bpb"] for m in report["pilot"].values())):
                if not (name in ("gdn_qsa","kda_dsa") and set(compatible)&{"gdn_qsa","kda_dsa"}):
                    compatible.append(name)
            if len(compatible)>1:
                options["+".join(compatible)] = {k:v for n in compatible for k,v in VARIANTS[n].items()}
    (OUT/"architecture.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
