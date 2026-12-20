"""Compare Qwen inference paths and verify graph reuse across prompts."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median

import torch
from transformers import AutoTokenizer

from nanochat.qwen_inference import GreedyGraph, prepare_inference
from scripts.qwen_quant_check import batches, evaluate, load, sync


@torch.no_grad()
def check(mode, rows, reference):
    model = load("bf16")
    if mode == "dynamic":
        prepare_inference(model, "fp8", cache=False)
    else:
        prepare_inference(model, mode)
    def forward(x, cache=None):
        return model(x, use_cache=True, past_key_values=cache, logits_to_keep=1)
    def run(x):
        out = forward(x)
        outputs = []
        for i in range(24):
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            outputs.append(token.item())
            if i < 23:
                out = forward(token, out.past_key_values)
        return outputs
    first = run(rows[:1])
    logits = forward(rows[:4]).logits.cpu()
    if mode == "dynamic":
        reference.append(logits)
    if mode == "fp8":
        torch.testing.assert_close(logits, reference[0], rtol=0, atol=0)
    together = []
    alone = []
    for group in rows.split(8):
        together.append(forward(group).logits.argmax(-1))
        alone.extend(forward(v).logits.argmax(-1) for v in group.split(1))
    changes = int((torch.cat(together)!=torch.cat(alone)).sum())
    torch.cuda.reset_peak_memory_stats()
    normal = []
    for _ in range(3):
        start = sync()
        assert run(rows[:1]) == first
        normal.append(24/(sync()-start))
    memory = torch.cuda.max_memory_allocated()/2**20
    graph = GreedyGraph(model, 256)
    graph.generate(rows[:1],24,[])
    speeds = []
    for _ in range(3):
        start = sync()
        ids = graph.generate(rows[:1],24,[])
        speeds.append(24/(sync()-start))
    graph_memory = torch.cuda.max_memory_allocated()/2**20
    # Hold KV layout and attention mask fixed while comparing graph vs eager.
    eager = GreedyGraph(model, 256)
    out = model(rows[:1], past_key_values=eager.cache, cache_position=eager.positions[:128],
                use_cache=True, logits_to_keep=1)
    eager.token.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
    static = [eager.token.item()]
    for pos in range(128,151):
        eager.pos.fill_(pos)
        eager.token.copy_(eager._step())
        static.append(eager.token.item())
    assert static == ids
    short = rows[1:2,:31]
    repeated = graph.generate(short,24,[])
    fresh = GreedyGraph(model, 256).generate(short,24,[])
    assert repeated == fresh
    return dict(tps=median(normal), graph_tps=median(speeds), mib=memory, ppl=evaluate(model,rows),
                graph_mib=graph_memory, batch_changes=changes, same_static=static==ids,
                same_dynamic=(ids==first), reset_ok=repeated==fresh)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    rows = batches(args.data/"LCCC-base_valid.json",tok,64)
    results = {}
    reference = []
    for mode in ("bf16","dynamic","fp8","fp8-row","int8"):
        results[mode] = check(mode, rows, reference)
        print(mode,results[mode], flush=True)
        args.output.write_text(json.dumps(results,indent=2))
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
