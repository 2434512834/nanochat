"""Command line entry point for manual INT8 exports."""

import argparse
import json
from pathlib import Path

import torch

from quantization.deployment import export_int8, inspect_package, load_quantized_deployment


def _validate(package, device):
    from chat.engine import KVCache

    model, tokenizer, _ = load_quantized_deployment(package, device)
    config = model.config
    device = model.get_device()
    can_decode = config.sequence_len > 1
    prefill_limit = min(16, config.sequence_len - int(can_decode))
    tokens = [tokenizer.get_bos_token_id(), *tokenizer.encode("NanoChat")][:prefill_limit]
    expected_pos = len(tokens) + int(can_decode)
    inputs = torch.tensor([tokens], device=device)
    cache = KVCache(
        1, config.n_kv_head, expected_pos, config.n_embd // config.n_head,
        config.n_layer, device, model.compute_dtype,
    )
    with torch.inference_mode():
        logits = model(inputs, kv_cache=cache)
        if not bool(logits.isfinite().all()) or cache.get_pos() != len(tokens):
            raise RuntimeError("Deployment prefill validation failed")
        if can_decode:
            decoded = model(logits[:, -1:].argmax(dim=-1), kv_cache=cache)
            if not bool(decoded.isfinite().all()) or cache.get_pos() != expected_pos:
                raise RuntimeError("Deployment cached decode validation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input-dir", type=Path)
    mode.add_argument("--inspect-package", type=Path)
    mode.add_argument("--validate-package", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    try:
        if args.inspect_package is not None:
            manifest, digest = inspect_package(args.inspect_package)
            package_size = sum(record["size_bytes"] for record in manifest["artifacts"].values())
            package_size += sum(
                (args.inspect_package / name).stat().st_size
                for name in ("manifest.json", "manifest.sha256")
            )
            print(json.dumps({
                **manifest,
                "deployment_artifact_sha256": digest,
                "package_size_bytes": package_size,
            }, indent=2))
        elif args.validate_package is not None:
            _validate(args.validate_package, args.device)
            print("INT8 deployment verified in a fresh process")
        else:
            input_dir = args.input_dir or Path(__file__).resolve().parent / "inbox"
            print(export_int8(input_dir, args.output_dir, args.device))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"quantization: {exc}\n")


if __name__ == "__main__":
    main()
