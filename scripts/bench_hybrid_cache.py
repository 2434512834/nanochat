"""Compare full and recurrent-layer-aware KV allocation with identical weights."""
import argparse
import json
from statistics import median

import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filled", action="store_true", help="Fill each context with real tokens before timing decode")
    filled = parser.parse_args().filled
    torch.manual_seed(42)
    cfg = GPTConfig(sequence_len=32768 if filled else 128, vocab_size=256, n_layer=4, n_embd=128,
                    n_head=4, n_kv_head=4, qsa_budget=16, compute_dtype="float32")
    model = GPT(cfg).cuda().eval()
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    ids = torch.randint(256, (1, 65), device="cuda")
    expected = model(ids)
    for capacity in (4096, 16384, 32768):
        if filled:
            long_ids = torch.randint(256, (1, capacity), device="cuda")
        for layout in ("full", "compact"):
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            cache = KVCache(1, 4, capacity, 32, 4, "cuda", torch.float32,
                            kv_layers=model.kv_cache_layers() if layout == "compact" else None)
            elapsed = []
            if filled:
                for chunk in long_ids[:, :-8].split(256, dim=1):
                    model(chunk, kv_cache=cache, logits_mode="none")
                torch.cuda.synchronize()
                logits = []
                for token in long_ids[:, -8:].split(1, dim=1):
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    logits.append(model(token, kv_cache=cache))
                    end.record()
                    end.synchronize()
                    elapsed.append(start.elapsed_time(end))
                output = torch.cat(logits, dim=1)
                if layout == "full":
                    baseline = output.cpu()
                torch.testing.assert_close(output.cpu(), baseline)
                print(json.dumps(dict(capacity=capacity, layout=layout, input_tokens=capacity,
                                      peak_extra_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
                                      decode_ms=median(elapsed[2:]),
                                      max_logit_difference=(output.cpu()-baseline).abs().max().item())), flush=True)
                del cache, logits, output
                continue
            for iteration in range(8):
                cache.reset()
                prefix = model(ids[:, :32], kv_cache=cache)
                middle = model(ids[:, 32:64], kv_cache=cache)
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                last = model(ids[:, 64:], kv_cache=cache)
                end.record()
                end.synchronize()
                if iteration >= 2:
                    elapsed.append(start.elapsed_time(end))
            output = torch.cat((prefix, middle, last), dim=1)
            torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)
            print(json.dumps(dict(capacity=capacity, layout=layout, input_tokens=65,
                                  kv_mib=(cache.k_cache.nbytes + cache.v_cache.nbytes)/2**20,
                                  peak_extra_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
                                  decode_ms=median(elapsed),
                                  max_logit_difference=(output-expected).abs().max().item())))
            del cache, prefix, middle, last, output


if __name__ == "__main__":
    main()
