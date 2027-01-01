"""Verify an FP32 LoRA merge and publish a Nanochat inference export."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, load_model
from nanochat.common import resolve_precision_policy
from nanochat.lora import apply_adapter, load_adapter, merge
from nanochat.quantization.artifact import sha
from scripts.convert_model import DTYPES, WEIGHTS, publish_export


def export_merged(source, model_tag, adapter, output, *, step=None, fmt="native", dtype="float32"):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    adapter = Path(adapter)
    digest = sha(adapter)
    document = load_adapter(adapter)
    if sha(adapter) != digest:
        raise ValueError("LoRA adapter changed while loading")
    device = torch.device("cpu")
    model, tokenizer, metadata = load_model(
        source, device, "eval", model_tag=model_tag, step=step, purpose="inference",
        precision_policy=resolve_precision_policy(device, "float32", strict_fp32=True),
    )
    apply_adapter(model, document, metadata)
    policy = model.context_policy
    limit = min(policy.train_context_len, policy.runtime_max_len)
    probes = [torch.tensor([tokenizer.encode(text, prepend=tokenizer.get_bos_token_id())[:limit]])
              for text in ("你好，世界！", "Hello, world!")]
    with torch.no_grad():
        expected = [model(tokens) for tokens in probes]
        merge(model)
        errors = []
        for tokens, reference in zip(probes, expected):
            actual = model(tokens)
            try:
                torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
            except AssertionError as error:
                raise ValueError(f"FP32 LoRA merge verification failed: {error}") from error
            errors.append((actual - reference).abs().max().item())
    receipt = publish_export(model, tokenizer, metadata, fmt, dtype, output, lora_adapter_sha256=digest)
    return {**receipt, "lora_adapter_sha256": digest, "merge_logits_max_abs_error": max(errors)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=CHECKPOINT_FAMILIES, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", dest="fmt", choices=WEIGHTS, default="native")
    parser.add_argument("--dtype", choices=DTYPES, default="float32")
    try:
        print(json.dumps(export_merged(**vars(parser.parse_args(argv))), allow_nan=False))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
