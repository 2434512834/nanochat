"""Paired next-byte pilots with a separate document split for promotion."""
import argparse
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
PILOT_SEEDS = (41, 83)
CONFIRMATION_SEEDS = (101, 103, 107)


def _stage_evidence(rows, seeds, candidates):
    indexed = {}
    for key, results in rows.items():
        seed = next((seed for seed in seeds if key == str(seed) or type(key) is int and key == seed), None)
        if seed is None or seed in indexed or not isinstance(results, dict):
            return {name: {"status": "unverified", "reason": "invalid_seed_records"} for name in candidates}
        indexed[seed] = results
    evidence = {}
    thresholds = {"bpb": (0.99, False), "tokens_per_sec": (0.25, True), "peak_mib": (2, False)}
    for name in candidates:
        by_seed = {}
        for seed in seeds:
            arms = indexed.get(seed, {})
            dense, candidate = arms.get("dense"), arms.get(name)
            if not all(isinstance(record, dict) and all(
                type(record.get(metric)) in (int, float) and 0 <= record[metric] < math.inf
                and (metric == "bpb" or record[metric] > 0)
                for metric in thresholds
            ) for record in (dense, candidate)):
                by_seed[seed] = {"status": "unverified", "reason": "missing_or_invalid_measurement"}
                continue
            failed = [metric for metric, (factor, lower_bound) in thresholds.items()
                      if (candidate[metric] < factor * dense[metric] if lower_bound
                          else candidate[metric] > factor * dense[metric])]
            by_seed[seed] = dict(status="failed" if failed else "passed", failed_metrics=failed,
                                 baseline={k: dense[k] for k in thresholds},
                                 candidate={k: candidate[k] for k in thresholds})
        states = {row["status"] for row in by_seed.values()}
        status = "unverified" if "unverified" in states else "failed" if "failed" in states else "passed"
        evidence[name] = dict(status=status, seeds=by_seed)
    return evidence


def verify_promotion(report):
    """Recompute promotions from paired measurements, including legacy reports."""
    pilot, confirmation = (report.get(key) or {} for key in ("pilot", "confirmation"))
    if not isinstance(pilot, dict) or not isinstance(confirmation, dict):
        raise ValueError("Promotion stages must be mappings of seeds to results")
    screened = _stage_evidence(pilot, PILOT_SEEDS, sorted(set(VARIANTS) - {"dense"}))
    shortlist = [name for name in VARIANTS if name in screened and screened[name]["status"] == "passed"]
    candidates = set(shortlist)
    compatible = _combination(shortlist, screened)
    if len(compatible) > 1:
        candidates.add("+".join(compatible))
    confirmed = _stage_evidence(confirmation, CONFIRMATION_SEEDS, sorted(candidates))
    return dict(evidence_version=2, pilot_shortlist=shortlist, pilot_evidence=screened,
                confirmation_evidence=confirmed,
                promoted=[name for name, evidence in confirmed.items() if evidence["status"] == "passed"])


def _combination(shortlist, screened):
    compatible = []
    for name in sorted(shortlist, key=lambda n: sum(r["candidate"]["bpb"] for r in screened[n]["seeds"].values())):
        if name in ("gdn_qsa", "kda_dsa") and set(compatible) & {"gdn_qsa", "kda_dsa"}:
            continue
        compatible.append(name)
    return compatible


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "architecture.json")
    output = parser.parse_args(argv).output
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source = Path("data/mid_reviewed/knowledge.jsonl")
    docs = sorted({json.loads(s)["text"] for s in source.read_bytes().splitlines()})
    random.Random(2026).shuffle(docs)
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  gate="BPB improves >= 1% on every seed, speed >= 25% of dense, peak memory <= 2x dense",
                  pilot={}, confirmation={}, promoted=[])
    options = dict(VARIANTS)
    for stage,seeds,steps,held in (("pilot",PILOT_SEEDS,40,docs[:240]),
                                   ("confirmation",CONFIRMATION_SEEDS,120,docs[240:480])):
        dev = batches(held,24,991)
        for seed in seeds:
            train = batches(docs[480:],steps,seed)
            measured = {}
            for name,params in options.items():
                measured[name] = run(params,seed,train,dev)
                print(stage,seed,name,measured[name],flush=True)
            report[stage][seed] = measured
        if stage=="pilot":
            verified = verify_promotion(report)
            passed = verified["pilot_shortlist"]
            if not passed:
                break
            options = {name:VARIANTS[name] for name in ["dense"]+passed}
            compatible = _combination(passed, verified["pilot_evidence"])
            if len(compatible)>1:
                options["+".join(compatible)] = {k:v for n in compatible for k,v in VARIANTS[n].items()}
    report.update(verify_promotion(report))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__=="__main__":
    main()
