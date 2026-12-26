"""Offline equal-position Qwen3 retrieval diagnostics using nanochat packed KV."""

import argparse
import json
from pathlib import Path
import torch
from nanochat.quantization.cache import PackedCache


def adapter(model, capacity, kind):
    from transformers import DynamicCache

    if kind == "bf16":
        return DynamicCache(config=model.config)

    class Store(DynamicCache):
        """One fixed batch, sequential layers and no beam reordering."""

        def __init__(self):
            super().__init__(config=model.config)
            self.data = PackedCache.for_qwen(
                model,
                1,
                capacity,
                "int4" if kind in ("int4block", "int4prompt") else kind,
                block=kind in ("int4block", "int4prompt"),
            )
            self.position = self.next_layer = 0

        def get_seq_length(self, layer_idx=0):
            return self.position

        def get_mask_sizes(self, cache_position, layer_idx):
            return self.position + cache_position.shape[0], 0

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            if self.next_layer != layer_idx:
                raise ValueError("Unexpected KV update order")
            k, v = key_states.transpose(1, 2), value_states.transpose(1, 2)
            if layer_idx == 0:
                self.length = k.size(1)
            if self.length != k.size(1):
                raise ValueError("Unequal KV append lengths")
            out = self.data.store_quantized(
                layer_idx, k, v, self.position, dense_prefill=kind == "int4prompt"
            )
            self.next_layer = (layer_idx + 1) % self.data.n_layers
            if not self.next_layer:
                self.position += self.length
                self.data.cache_seqlens.fill_(self.position)
            return tuple(t.transpose(1, 2) for t in out)

    return Store()


def prompt(tok, n):
    marker = "【插入位置】"
    text = tok.apply_chat_template(
        [
            dict(
                role="user",
                content="请从下面的档案中找出唯一的通行代号。"
                + marker
                + "只输出通行代号，不要解释。",
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    def encode(t):
        return tok.encode(t, add_special_tokens=False)

    left, right = map(encode, text.split(marker))
    needle = encode("档案：通行代号是K728。")
    count = n - len(left) - len(right) - len(needle)
    if count < 0:
        raise ValueError("Prompt too short")
    filler = (encode("一条普通的天气记录，今天多云，适合步行。") * count)[:count]
    return left + filler[: count // 3] + needle + filler[count // 3 :] + right


@torch.inference_mode()
def run(model, tok, n, kind):
    if n + 6 > model.config.max_position_embeddings:
        raise ValueError("Model context exceeded")
    cache = adapter(model, n + 6, kind)
    tokens = torch.tensor([prompt(tok, n)], device=model.device)
    result = []
    first = None
    torch.cuda.reset_peak_memory_stats()
    for i in range(7):
        logits = model(
            tokens, past_key_values=cache, use_cache=True, logits_to_keep=1
        ).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        if not i:
            first = logits.float().cpu()
        tokens = logits[:, -1].argmax(-1, keepdim=True)
        result.append(tokens.item())
    assert cache.get_seq_length() == n + 6
    if kind == "bf16":
        size = sum(
            t.nbytes for layer in cache.layers for t in (layer.keys, layer.values)
        )
    else:
        size = cache.data.storage_bytes()
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    end = next((i for i, t in enumerate(result) if t in eos), len(result))
    reply = tok.decode(result[:end])
    return dict(
        length=n,
        kind=kind,
        peak=torch.cuda.max_memory_allocated(),
        cache_bytes=size,
        reply=reply,
        exact=reply == "K728" and end < len(result),
        ids=result,
    ), first


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModelForCausalLM

    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[128, 512, 1024, 2048, 4096, 8192, 12288],
    )
    p.add_argument("--formats", nargs="+", default=["int8", "int4", "e4m3"])
    p.add_argument("--weights", choices=["bf16", "fused", "native"], default="bf16")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
        )
        .eval()
        .cuda()
    )
    if args.weights != "bf16":
        from nanochat.quantization.qwen import convert_qwen

        convert_qwen(model, args.weights)
    with args.output.open("x") as f:
        for n in args.lengths:
            for kind in ("bf16", *args.formats):
                stats, logits = run(model, tok, n, kind)
                if kind == "bf16":
                    ref = logits
                stats["weights"] = args.weights
                stats["mae"] = (logits - ref).abs().mean().item()
                print(json.dumps(stats, ensure_ascii=False), file=f, flush=True)
                print(n, kind, stats["exact"], flush=True)
