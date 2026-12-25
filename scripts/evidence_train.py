"""Single-device answer supervision with optional evidence on native GPT attention."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint, tokenizer_sha256
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.tokenizer import get_tokenizer
from nanochat.training_routes.evidence import evidence_loss
from nanochat.training_routes.evidence_data import batch, load_splits, selected_link


@torch.inference_mode()
def evaluate(model, samples, budget, device, batch_size=64):
    """Greedy free generation. Only prompts enter the model, including on missing facts."""
    model.eval()
    buckets, results, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for x in samples:
        buckets[len(x.prefix)].append(x)
    for length, rows in buckets.items():
        for i in range(0, len(rows), batch_size):
            subset = rows[i:i+batch_size]
            ids = torch.tensor([x.prefix for x in subset], device=device)
            for _ in range(min(budget, model.config.sequence_len-length+1)):
                guess = model(ids, logits_mode="last").argmax(-1)
                ids = torch.cat([ids, guess], 1)
            for x, generated in zip(subset, ids[:, length:].tolist(), strict=True):
                # Answer includes the assistant end marker. Anything after it is ignored.
                ok = generated[:len(x.answer)] == x.answer
                results[x.task].append(ok)
                groups[x.group].append(ok)
    return dict(exact=sum(map(sum, results.values())), total=len(samples),
                complete=sum(all(v) for v in groups.values()), groups=len(groups),
                tasks={k: [sum(v), len(v)] for k, v in sorted(results.items())})


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--source-step", type=int)
    p.add_argument("--mode", choices=("plain", "target", "entity", "links", "copy"), required=True)
    p.add_argument("--weight", type=float)
    # Legacy reproduction and resume only. New recipes use a constant weight.
    p.add_argument("--decay", choices=("constant", "cosine"), default="constant", help=argparse.SUPPRESS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=80)
    p.add_argument("--max-new-tokens", type=int, default=4)
    p.add_argument("--lr", type=float)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--resume-step", type=int)
    a = p.parse_args(argv)
    if a.weight is None:
        a.weight = 0. if a.mode == "plain" else .5
    if a.lr is None:
        a.lr = 2e-5 if a.source_dir else .003
    if (a.source_dir is None) != (a.source_step is None) or (a.source_step or 0) < 0:
        p.error("Supply both source path and step")
    if min(a.batch_size, a.steps, a.eval_every, a.max_new_tokens) < 1 or not 0 < a.lr < math.inf:
        p.error("Invalid step, generation, batch or learning rate setting")
    if (not 0 <= a.weight < math.inf or (a.weight == 0) != (a.mode == "plain")
            or a.mode == "plain" and a.decay != "constant"):
        p.error("Use a positive finite weight for evidence and zero for plain")
    if (a.resume_step is not None and not 0 < a.resume_step < a.steps
            or a.stop_at is not None and not (a.resume_step or 0) < a.stop_at < a.steps):
        p.error("Require 0 < resume-step < stop-at < steps for selected boundaries")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("This trainer supports a single process")
    return a


def run(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    source_id = None
    if a.source_dir:
        state, _, source, tok = load_checkpoint_with_tokenizer(a.source_dir, a.source_step, "cpu")
        cfg = parse_model_config(source, require_digest=True)
        source_id = source["checkpoint_id"]
    else:
        tok = get_tokenizer()
        cfg = GPTConfig(n_layer=3, n_head=3, n_kv_head=1, n_embd=96, ffn_hidden_dim=256,
                        ffn_activation="swiglu", sequence_len=192, vocab_size=tok.get_vocab_size(),
                        compute_dtype="float32", embedding_precision="C")
    if (cfg.n_layer < 2 or cfg.text_profile != "native" or cfg.experts or cfg.use_mla
            or cfg.dsa_top_k or cfg.qsa_budget or cfg.attention_variant or cfg.attention_dropout
            or cfg.mx_qat or cfg.vision_image_size or cfg.mtp_attention):
        raise ValueError("Use native dense GQA/MHA, at least two layers and no dropout or MTP")
    splits, hashes = load_splits(a.data, tok, cfg.n_layer, cfg.sequence_len, copy=a.mode == "copy")
    if any(len(ex.answer) > a.max_new_tokens for k in ("dev", "test") for ex in splits[k]):
        raise ValueError("Evaluation requires more generation tokens")
    if a.mode != "plain":
        required = "entity" if a.mode == "entity" else "target"
        if not any(selected_link(e, required) for x in splits["train"] for e in x.links):
            raise ValueError("Training split contains no " + (
                "entity links" if required == "entity" else "answer-source links"))
    binding = bind_model_config(cfg)
    contract = dict(version=1, data=hashes, tokenizer=tokenizer_sha256(tok), source=source_id,
                    model=binding["model_config_sha256"], torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    settings={k:v for k,v in vars(a).items()
                              if k not in ("data", "output", "source_dir", "resume_step", "stop_at")})
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    model.fused_softcap_ce = False
    if a.source_dir:
        model.load_state_dict(state)
        del state
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    start, curve = a.resume_step or 0, []
    if start:
        weights, optimizer, meta, _ = load_checkpoint_with_tokenizer(a.output, start, "cpu", load_optimizer=True)
        if meta.get("evidence_contract") != contract:
            raise ValueError("Resume contract differs from inputs, source, architecture or training settings")
        model.load_state_dict(weights)
        opt.load_state_dict(optimizer)
        curve = meta["curve"]
        del weights, optimizer
    else:
        a.output.mkdir(exist_ok=False, parents=True)
    if (a.output / "result.json").exists():
        raise ValueError("This experiment is complete")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds = 0.
    for step in range(start+1, a.steps+1):
        model.train()
        # Stateless sampling and no dropout make resume independent of dev cadence.
        selected = random.Random(f"{a.seed}:{step}").choices(splits["train"], k=a.batch_size)
        ids, labels, links = batch(selected, device, "links" if a.mode == "copy" else a.mode)
        phase = (step-1) / max(a.steps-1, 1)
        fade = (1 + math.cos(math.pi*phase))/2
        weight = a.weight * (fade if a.decay == "cosine" else 1.)
        opt.param_groups[0]["lr"] = a.lr * (.1 + .9 * fade)
        opt.zero_grad(set_to_none=True)
        begin = time.perf_counter()
        total, ce, aux = evidence_loss(model, ids, labels, links, weight=weight if links else 0.)
        if not total.isfinite():
            raise ValueError("Nonfinite training objective")
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - begin
        if step % a.eval_every == 0 or step == a.steps:
            dev = evaluate(model, splits["dev"], a.max_new_tokens, device)
            curve.append(dict(step=step, ce=ce.item(), aux=aux.item(), weight=weight,
                              grad_norm=grad.item(), dev=dev))
            print(json.dumps(curve[-1]), flush=True)
        if step % a.eval_every == 0 or step in (a.steps, a.stop_at):
            save_checkpoint(a.output, step, model.state_dict(), opt.state_dict(),
                            {**binding, "step": step, "evidence_contract": contract, "curve": curve},
                            tokenizer=tok)
        if step == a.stop_at:
            return
    # Choose on development groups first. Ties prefer exact individual answers then earlier steps.
    best = max(curve, key=lambda x: (x["dev"]["complete"], x["dev"]["exact"], -x["step"]))
    state, _, meta, _ = load_checkpoint_with_tokenizer(a.output, best["step"], "cpu")
    if meta["evidence_contract"] != contract:
        raise ValueError("Selected checkpoint belongs to a different experiment")
    model.load_state_dict(state)
    report = dict(contract=contract, curve=curve, best_step=best["step"], checkpoint=meta["checkpoint_id"],
                  test=evaluate(model, splits["test"], a.max_new_tokens, device),
                  segment_steps=a.steps-start, segment_update_seconds=seconds,
                  peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    with (a.output / "result.json").open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2, allow_nan=False)


def main(argv=None, *, gpu_family=None):
    a = options(argv)
    if gpu_family:
        from scripts.launch_text import choose_device
        if a.device != "cuda":
            raise ValueError("GPU launchers require --device cuda")
        choose_device(gpu_family, "auto", live=True)
    run(a)


if __name__ == "__main__":
    main()
