"""Small fixed-update learning probes. No changes to production hyperparameters."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.packing_ab import corpus, evaluate, example
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.gpt import GPT, GPTConfig
from nanochat.layer_monitor import LayerMonitor
from nanochat.local_recipe import build
from nanochat.mix_calibration import calibrate_mixture
from nanochat.offline_mixture import freeze_next
from nanochat.tokenizer import RustBPETokenizer


def train(tok, rows, width, kv, lr, candidate):
    torch.manual_seed(74)
    model = GPT(GPTConfig(sequence_len=96, vocab_size=tok.get_vocab_size(), n_layer=2, n_head=width//64,
                          n_kv_head=kv, n_embd=width, compute_dtype="bfloat16", ffn_activation="swiglu")).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    ratio = width/256 if candidate else 1.
    if candidate:
        # Readout scaling is applied before softcap. Keep Muon and AdamW grouping.
        model.lm_head.register_forward_hook(lambda m, xs, output: output / ratio)
    opt = model.setup_optimizer(matrix_lr=lr/ratio, embedding_lr=.02*ratio**.5,
                                unembedding_lr=.003*ratio**.5, scalar_lr=.05)
    monitor = LayerMonitor(model)
    ids = torch.full((len(rows), 97), tok.get_bos_token_id())
    masks = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        x, mask, _ = render_supervised_conversation(tok, row)
        ids[i, :len(x)] = torch.tensor(x)
        masks[i, :len(x)] = torch.tensor(mask)
    targets = ids[:, 1:].masked_fill(~masks[:, 1:], -1).cuda()
    inputs = ids[:, :-1].cuda()
    for i in range(0, len(rows), 2):
        opt.zero_grad(set_to_none=True)
        if i+2 == len(rows):
            with monitor.sample():
                loss = model(inputs[i:i+2], targets[i:i+2])
            loss.backward()
            monitor.before_step()
        else:
            model(inputs[i:i+2], targets[i:i+2]).backward()
        opt.step()
    report = monitor.finish(loss.item(), opt.last_step_stats["clip_coefficient"])
    model.eval()
    return model, report


def score(model, tok):
    return evaluate(model, tok, corpus()[1], lambda docs: dict(document_ids=docs, reset_document_positions=True))


def run(tok, out):
    out.mkdir(exist_ok=False)
    for split, items in zip(("train", "dev"), corpus()):
        with (out/(split+".jsonl")).open("x", encoding="utf-8") as f:
            for domain, name in items:
                print(json.dumps(dict(example(domain, name), domain=domain)), file=f)
    spec = dict(sources=[dict(id="zh", path=str(out.resolve()), kind="jsonl")],
                weights=dict(copy=.5, name=.5), field="domain", seed=14, samples=96)
    fixed, rows, _ = build(spec, tok, 97)
    reference, diag = train(tok, rows, 256, 2, .008, False)
    proxy, _ = train(tok, rows, 128, 2, .008, False)
    counts = {k: r["supervised"] for k, r in fixed["distribution"]["domain"].items()}
    calibrated = calibrate_mixture(counts, spec["weights"]).proposed_multipliers
    adjusted, adjusted_rows, _ = build(dict(spec, weights=calibrated), tok, 97)
    excess, excess_rows = freeze_next(spec, reference, proxy, tok, 97, dict(copy=True, name=True),
                                      low=.25, high=.75, rate=2.)
    for arm, plan, data in (("A", fixed, rows), ("B", adjusted, adjusted_rows), ("C", excess, excess_rows)):
        (out/f"{arm}.json").write_text(json.dumps(plan), encoding="utf-8")
        model = reference if arm == "A" else train(tok, data, 256, 2, .008, False)[0]
        print(json.dumps(dict(arm=arm, weights=plan["spec"]["weights"], counts=plan["distribution"]["domain"],
                              **score(model, tok))), flush=True)
    for width in (256, 384, 512):
        for kv in sorted({2, width//128}):
            for candidate in (False, True):
                for lr in (.004, .008, .016):
                    model, diagnostics = train(tok, rows, width, kv, lr, candidate)
                    record = dict(width=width, kv=kv, candidate=candidate, lr=lr, **score(model, tok))
                    name = f"{width}-{kv}-{int(candidate)}-{lr}.json"
                    (out/name).write_text(json.dumps(dict(record, diagnostics=diagnostics), allow_nan=False))
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sha = hashlib.sha256((args.tokenizer / "tokenizer.json").read_bytes()).hexdigest()
    run(RustBPETokenizer.from_directory(args.tokenizer, expected_sha256=sha), args.output)
