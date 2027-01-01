"""Capacity checks for the single-GPU Dense launcher."""
from contextlib import redirect_stdout
import math
import shutil
import sys

import torch
import yaml

from nanochat.ffn import resolve_ffn_width
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_config import DEFAULT_VOCAB_SIZE, head_layout


def capacity(config, base_steps, sft_steps, free_bytes):
    if any(type(n) is not int or n <= 0 for n in (base_steps, sft_steps)):
        raise ValueError("positive integer step counts required")
    model = config["model"]
    depth = model["depth"]
    kv = {"mha": None, "gqa-2": 2, "gqa-4": 4}[model["attention"]]
    width, heads, kv = head_layout(depth, model["aspect_ratio"], model["head_dim"], kv)
    activation = model["ffn_activation"]
    hidden = resolve_ffn_width(width, activation, expansion=model.get("ffn_expansion"),
                               hidden=model.get("ffn_hidden_dim"), align=model.get("ffn_align", 128))
    vocab = config["tokenizer"].get("vocab_size", DEFAULT_VOCAB_SIZE)
    with redirect_stdout(sys.stderr), torch.device("meta"):
        network = GPT(GPTConfig(n_layer=depth, n_embd=width, n_head=heads, n_kv_head=kv,
                                vocab_size=vocab, sequence_len=model["context"],
                                ffn_activation=activation, ffn_hidden_dim=hidden))
    params = sum(p.numel() for p in network.parameters())
    # Reserve 20 bytes/parameter for weights, optimizer and copies, plus metadata.
    version = params * 20 + (32 << 20)
    base_interval = max(5, math.ceil(base_steps / 16))
    sft_interval = max(2, math.ceil(sft_steps / 12))
    evaluation = config["evaluation"].get("sft_every", 2)
    # BASE evaluates at a multiple of the save interval. Every SFT validation
    # may improve. Include step zero for both stages, interruption and staging.
    versions = (math.ceil(base_steps / base_interval) + math.ceil(sft_steps / sft_interval)
                + (sft_steps // evaluation if evaluation > 0 else 0) + 4)
    required = versions * version + (4 << 30)
    if required > free_bytes:
        raise ValueError(f"checkpoint plan needs {required} bytes including reserve, free {free_bytes}")
    return base_interval, sft_interval, params, versions, required


def check_a800_window(config):
    if config["device"] != "a800" or "base" not in config["selected"]:
        return
    from nanochat.training_ops.formal_recipe import _base_stage
    from scripts.training_cli import base_parser
    args = base_parser().parse_args(_base_stage(config)["args"])
    if args.attention != "dsa":
        return
    # Count only dense query projections. Even this subset can rule out a plan.
    width, _, _ = head_layout(args.depth, args.aspect_ratio, args.head_dim, None)
    seconds = 6 * args.depth * width**2 * config["template"]["base_input_tokens"] / 312e12
    if seconds > config["budget"]["base_time_budget"]:
        raise ValueError(f"A800 BASE query projections alone require >= {seconds:.0f}s at 312 TFLOP/s; "
                         "reduce the token budget or use scripts.dense_campaign for a Dense model")


if __name__ == "__main__":
    path, root, base, sft = sys.argv[1:]
    with open(path, encoding="utf8") as stream:
        print(*capacity(yaml.safe_load(stream), int(base), int(sft), shutil.disk_usage(root).free))
