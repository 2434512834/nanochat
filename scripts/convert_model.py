"""Export a completed Nanochat checkpoint or verify a local inference export.

Native: use load_native(path) to obtain a GPT and its tokenizer.
HF: install transformers>=4.57 and safetensors alongside nanochat, then load with
AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="auto").
Load the matching tokenizer with AutoTokenizer.from_pretrained(path, trust_remote_code=True).
Use load_tokenizer(path) when working directly with the native tokenizer.
HF generation accepts unpadded inputs and recomputes the prefix each step.
The export retains stricter source context limits and caps them at training length.
Export publishes after source parity checks. Standalone verify checks artifact
integrity and runs an inference smoke test without the source checkpoint.
"""

import argparse
from pathlib import Path
import re
import tempfile

from filelock import FileLock
import torch

from nanochat.chat_protocol import checkpoint_chat_protocol
from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, load_model
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine
from nanochat.generation.cache import KVCache, model_cache_options
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.quantization.artifact import dump, sha
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.admission import parse_training_row


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
WEIGHTS = {"native": "model.pt", "hf": "model.safetensors"}
ADAPTER = b"from nanochat.hf_export import NanochatConfig, NanochatForCausalLM\n"
HF_ADAPTERS = {
    "configuration_nanochat.py": b"from nanochat.hf.configuration_nanochat import NanochatConfig\n",
    "modeling_nanochat.py": b"from nanochat.hf.modeling_nanochat import NanochatForCausalLM\n",
    "tokenization_nanochat.py": b"from nanochat.hf.tokenization_nanochat import NanochatTokenizer\n",
}
COMMON_FILES = {"config.json", "tokenizer.nanochat.json"}


def _read(path):
    return parse_training_row(path.read_bytes())


def _protocol(record):
    return checkpoint_chat_protocol({"chat_protocol": record}) if record is not None else None


def _verify_files(path, expected=None):
    manifest_path = path / "manifest.json"
    if path.is_symlink() or not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Missing regular export manifest")
    if expected is not None and sha(manifest_path) != expected:
        raise ValueError("Export manifest digest mismatch")
    manifest = _read(manifest_path)
    fmt = manifest.get("format")
    version = manifest.get("format_version")
    if type(version) is not int or (version, fmt) not in {(1, "native"), (1, "hf"), (2, "hf")}:
        raise ValueError("Unsupported model export version")
    if fmt not in WEIGHTS or manifest.get("dtype") not in DTYPES:
        raise ValueError("Unsupported model export format or dtype")
    if not re.fullmatch(r"[0-9a-f]{32}", manifest.get("source_checkpoint_id") or ""):
        raise ValueError("Invalid export checkpoint ID")
    names = COMMON_FILES | {WEIGHTS[fmt]}
    if version == 2:
        names |= HF_ADAPTERS.keys() | {"tokenizer_config.json"}
    elif fmt == "hf":
        names.add("modeling_nanochat.py")
    hashes = manifest.get("files")
    if (not isinstance(hashes, dict) or set(hashes) != names
            or {file.name for file in path.iterdir()} != names | {"manifest.json"}):
        raise ValueError("Unexpected or missing export files")
    for name in names:
        file = path / name
        if file.is_symlink() or not file.is_file() or sha(file) != hashes[name]:
            raise ValueError(f"Export file digest mismatch: {name}")
    adapters = HF_ADAPTERS if version == 2 else {"modeling_nanochat.py": ADAPTER} if fmt == "hf" else {}
    if any((path / name).read_bytes() != contents for name, contents in adapters.items()):
        raise ValueError("Unexpected Nanochat Transformers adapter")
    return manifest


def _metadata(path, manifest):
    document = _read(path / "config.json")
    config = parse_model_config(document["nanochat_config"], require_digest=True)
    policy = document["context_policy"]
    if not isinstance(policy, dict) or set(policy) != {"train_context_len", "runtime_max_len"}:
        raise ValueError("Invalid export context policy")
    context = resolve_context_policy(config, {"context_policy": policy})
    protocol = _protocol(manifest["chat_protocol"])
    binding = manifest["tokenizer"]
    if binding["sha256"] != manifest["files"]["tokenizer.nanochat.json"]:
        raise ValueError("Export tokenizer binding mismatch")
    tokenizer = RustBPETokenizer.from_snapshot_bytes(
        (path / "tokenizer.nanochat.json").read_bytes(),
        versions=binding["versions"], expected_vocab_size=config.vocab_size,
    )
    if protocol is not None:
        tokenizer.chat_protocol_version = protocol["version"]
    if manifest["format"] == "hf" and document != _hf_config(
        document["nanochat_config"], policy, config.vocab_size, tokenizer, manifest["dtype"],
        legacy=manifest["format_version"] == 1,
    ):
        raise ValueError("Invalid Transformers export configuration")
    if manifest["format_version"] == 2 and _read(path / "tokenizer_config.json") != _hf_tokenizer_config(
        context.runtime_max_len, binding, protocol,
    ):
        raise ValueError("Invalid Transformers tokenizer configuration")
    return config, context, tokenizer


def _load_native(path, manifest, config, context, device):
    policy = resolve_precision_policy(device)
    apply_precision_policy(policy)
    config.compute_dtype = policy.dtype_name
    with torch.device("meta"):
        model = GPT(config)
    state = torch.load(path / WEIGHTS["native"], map_location="cpu", weights_only=True, mmap=True)
    _check_state(state, model.state_dict(), DTYPES[manifest["dtype"]])
    model.load_state_dict({key: value.to(device) for key, value in state.items()}, strict=True, assign=True)
    model.init_rotary_embeddings()
    model.configure_attention_backend(device)
    model.context_policy = context
    return model.eval()


def load_native(path, device="cpu", expected=None):
    """Load a verified native inference export for use with the Nanochat Engine."""
    path = Path(path)
    manifest = _verify_files(path, expected)
    if manifest["format"] != "native":
        raise ValueError("Expected a native model export")
    config, context, tokenizer = _metadata(path, manifest)
    return _load_native(path, manifest, config, context, torch.device(device)), tokenizer


def load_tokenizer(path, expected=None):
    """Restore the exact tokenizer from either export format."""
    path = Path(path)
    return _metadata(path, _verify_files(path, expected))[2]


def _hf_config(config, context, vocab_size, tokenizer, dtype, *, legacy=False):
    bos = tokenizer.get_bos_token_id()
    return dict(
        model_type="nanochat", architectures=["NanochatForCausalLM"],
        auto_map={
            "AutoConfig": "modeling_nanochat.NanochatConfig" if legacy else "configuration_nanochat.NanochatConfig",
            "AutoModelForCausalLM": "modeling_nanochat.NanochatForCausalLM",
        },
        nanochat_config=config, context_policy=context, vocab_size=vocab_size,
        max_position_embeddings=context["runtime_max_len"], torch_dtype=dtype,
        bos_token_id=bos, eos_token_id=[tokenizer.encode_special("<|assistant_end|>"), bos],
        pad_token_id=bos, tie_word_embeddings=False, use_cache=False,
    )


def _hf_tokenizer_config(runtime_max_len, binding, protocol):
    return dict(
        tokenizer_class="NanochatTokenizer", model_max_length=runtime_max_len,
        auto_map={"AutoTokenizer": ["tokenization_nanochat.NanochatTokenizer", None]},
        tokenizer_binding=binding, chat_protocol=protocol,
    )


def _check_state(state, template, dtype):
    if state.keys() != template.keys():
        raise ValueError("Export tensor names do not match the model architecture")
    for key, value in state.items():
        target = template[key]
        expected_dtype = dtype if target.is_floating_point() else target.dtype
        if value.shape != target.shape or value.dtype != expected_dtype:
            raise ValueError(f"Invalid exported tensor shape or dtype: {key}")


def _check_sharing(model):
    shared = model.lm_head.weight is model.transformer.wte.weight
    if shared != model.config.tie_word_embeddings:
        raise ValueError("Export output/embedding weight sharing mismatch")


def _accept_conversion(source, target, native, context, atol, rtol):
    source_model, source_tokenizer = source
    target_model, target_tokenizer = target
    backbone = target_model if native else target_model.model
    _check_sharing(source_model)
    if source_tokenizer.to_snapshot_bytes() != target_tokenizer.to_snapshot_bytes():
        raise ValueError("Export tokenizer snapshot mismatch")
    messages = [dict(role=role, content=content) for role, content in (
        ("user", "你好"), ("assistant", "你好！"), ("user", "Hello"), ("assistant", ""),
    )]
    cases = {}
    for tokenizer in (source_tokenizer, target_tokenizer):
        bos = tokenizer.get_bos_token_id()
        probes = {
            "chinese": [bos, *tokenizer.encode("你好，世界！")],
            "english": [bos, *tokenizer.encode("Hello, world!")],
            "multi_turn": tokenizer.render_for_completion({"messages": messages}),
            "special_tokens": [bos, *[tokenizer.encode_special(token) for token in (
                "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
                "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>",
            )]],
        }
        if cases and cases != probes:
            raise ValueError("Export tokenizer or chat encoding mismatch")
        cases = probes

    def check(actual, expected, label):
        try:
            torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)
        except AssertionError as error:
            raise ValueError(f"Conversion {label} mismatch: {error}") from error
        return (actual.float() - expected.float()).abs().max().item()

    def forward(ids):
        output = target_model(ids)
        return output if native else output.logits

    results = {}
    limit = context.runtime_max_len
    for name, prompt in cases.items():
        steps = min(4, max(1, limit - len(prompt))) if limit > 1 else 0
        prompt = prompt[:limit - steps]
        ids = torch.tensor([prompt])
        logits = forward(ids)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Export returned non-finite logits for {name}")
        logit_error = check(logits, source_model(ids), f"{name} logits")
        cache = KVCache(batch_size=1, seq_len=len(prompt), device=ids.device,
                        dtype=backbone.compute_dtype, **model_cache_options(backbone))
        incremental = torch.cat([backbone(token, kv_cache=cache) for token in ids.split(1, dim=1)], dim=1)
        cache_error = check(incremental, logits, f"{name} cache")
        row = dict(prompt_tokens=len(prompt), logits_max_abs_error=logit_error,
                   cache_max_abs_error=cache_error)
        if steps:
            options = dict(max_tokens=steps, temperature=0, enable_tools=False, return_metadata=True)
            _, _, [reference] = Engine(source_model, source_tokenizer).generate_batch(prompt, **options)
            if native:
                _, _, [generated] = Engine(target_model, target_tokenizer).generate_batch(prompt, **options)
                if generated != reference:
                    raise ValueError(f"Conversion {name} greedy generation or stop mismatch")
            else:
                generated = target_model.generate(ids, max_new_tokens=steps, do_sample=False, use_cache=False)
                if generated[0, len(prompt):].tolist() != reference["generated_token_ids"]:
                    raise ValueError(f"Conversion {name} greedy generation or stop mismatch")
            row.update(generated_tokens=reference["generated_count"], finish_reason=reference["finish_reason"])
        results[name] = row
    return dict(cases=results, atol=atol, rtol=rtol)


@torch.inference_mode()
def verify(path, expected=None, *, source=None):
    path = Path(path)
    manifest = _verify_files(path, expected)
    config, context, tokenizer = _metadata(path, manifest)
    if manifest["format"] == "native":
        model = _load_native(path, manifest, config, context, torch.device("cpu"))
    else:
        from safetensors.torch import load_file
        from nanochat.hf.modeling_nanochat import NanochatForCausalLM

        with torch.device("meta"):
            template = GPT(config).state_dict()
        state = load_file(path / WEIGHTS["hf"])
        _check_state(state, {"model." + key: value for key, value in template.items()},
                     DTYPES[manifest["dtype"]])
        del state
        # Use the installed adapter directly when verifying an arbitrary directory.
        model = NanochatForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype="auto",
        )
        if manifest["format_version"] == 2:
            from nanochat.hf.tokenization_nanochat import NanochatTokenizer

            hf_tokenizer = NanochatTokenizer.from_pretrained(path, local_files_only=True)
            probe = "Nanochat 中文 <|assistant_end|>"
            if hf_tokenizer(probe).input_ids != tokenizer.encode(probe):
                raise ValueError("Transformers tokenizer encoding differs from the native tokenizer")
            messages = [dict(role="system", content="Answer briefly."), dict(role="user", content="你好")]
            expected = tokenizer.render_for_completion({
                "messages": [*messages, dict(role="assistant", content="")],
            })
            if hf_tokenizer.apply_chat_template(messages, add_generation_prompt=True) != expected:
                raise ValueError("Transformers chat prompt differs from the native tokenizer")
    _check_sharing(model if manifest["format"] == "native" else model.model)
    logits = model(torch.tensor([[tokenizer.get_bos_token_id()]]))
    if manifest["format"] == "hf":
        logits = logits.logits
    if logits.shape != (1, 1, config.vocab_size) or not torch.isfinite(logits).all():
        raise ValueError("Export failed the inference smoke test")
    receipt = dict(format=manifest["format"], dtype=manifest["dtype"],
                checkpoint_id=manifest["source_checkpoint_id"], runtime_max_len=context.runtime_max_len,
                manifest_sha256=sha(path / "manifest.json"))
    if source is not None:
        backbone = model if manifest["format"] == "native" else model.model
        stored_dtype = DTYPES[manifest["dtype"]]
        original = source[0].state_dict()
        converted = backbone.state_dict()
        if original.keys() != converted.keys():
            raise ValueError("Source and converted tensor names differ")
        for name, tensor in original.items():
            expected_tensor = tensor.to(stored_dtype) if tensor.is_floating_point() else tensor
            if not torch.equal(expected_tensor, converted[name]):
                raise ValueError(f"Converted tensor values differ from source: {name}")
        tolerance = 0.05 if manifest["dtype"] == "bfloat16" else 0.0001
        receipt["acceptance"] = _accept_conversion(
            source, (model, tokenizer), manifest["format"] == "native", context, tolerance, tolerance,
        )
    return receipt


def publish_export(model, tokenizer, meta, fmt, dtype, output, *, lora_adapter_sha256=None):
    """Verify and publish a loaded CPU inference model in an existing export format."""
    if fmt not in WEIGHTS or dtype not in DTYPES:
        raise ValueError("Unsupported model export format or dtype")
    if fmt == "hf":
        from safetensors.torch import save_file

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        # Source validation is tied to its weights and runtime backend.
        policy = model.context_policy
        context = dict(train_context_len=policy.train_context_len,
                       runtime_max_len=min(policy.train_context_len, policy.runtime_max_len))
        config = bind_model_config(model.config)
        protocol = checkpoint_chat_protocol(meta)
        state = {
            key: tensor.detach().to(dtype=DTYPES[dtype]) if tensor.is_floating_point() else tensor.detach()
            for key, tensor in model.state_dict().items()
        }
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "export"
            stage.mkdir()
            (stage / "tokenizer.nanochat.json").write_bytes(tokenizer.to_snapshot_bytes())
            if fmt == "hf":
                document = _hf_config(config, context, model.config.vocab_size, tokenizer, dtype)
                for name, contents in HF_ADAPTERS.items():
                    (stage / name).write_bytes(contents)
                (stage / "tokenizer_config.json").write_bytes(dump(
                    _hf_tokenizer_config(context["runtime_max_len"], meta["tokenizer"], protocol)
                ))
                save_file({"model." + key: tensor.contiguous() for key, tensor in state.items()},
                          stage / WEIGHTS[fmt], metadata={"format": "pt"})
            else:
                document = dict(nanochat_config=config, context_policy=context)
                torch.save(state, stage / WEIGHTS[fmt])
            (stage / "config.json").write_bytes(dump(document))
            manifest = dict(
                format_version=2 if fmt == "hf" else 1, format=fmt, dtype=dtype,
                source_checkpoint_id=meta["checkpoint_id"],
                chat_protocol=protocol, tokenizer=meta["tokenizer"],
                files={file.name: sha(file) for file in stage.iterdir()},
            )
            if lora_adapter_sha256 is not None:
                manifest["lora_adapter_sha256"] = lora_adapter_sha256
            (stage / "manifest.json").write_bytes(dump(manifest))
            del state
            receipt = verify(stage, source=(model, tokenizer))
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
    return receipt


def export(source, model_tag, fmt, dtype, output, *, step=None):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    model, tokenizer, meta = load_model(
        source, torch.device("cpu"), "eval", model_tag=model_tag, step=step, purpose="inference",
    )
    return publish_export(model, tokenizer, meta, fmt, dtype, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export", help="Export a checkpoint eligible for formal inference")
    exporting.add_argument("--source", choices=CHECKPOINT_FAMILIES, required=True)
    exporting.add_argument("--model-tag", required=True)
    exporting.add_argument("--step", type=int)
    exporting.add_argument("--format", choices=WEIGHTS, required=True)
    exporting.add_argument("--dtype", choices=DTYPES, default="float32", help="Stored weight dtype")
    exporting.add_argument("--output", type=Path, required=True)
    checking = commands.add_parser("verify", help="Check integrity and run a CPU forward pass")
    checking.add_argument("--model", type=Path, required=True)
    checking.add_argument("--expected", help="Expected SHA-256 of manifest.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            receipt = export(args.source, args.model_tag, args.format, args.dtype, args.output, step=args.step)
        else:
            receipt = verify(args.model, args.expected)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(dump(receipt).decode())


if __name__ == "__main__":
    main()
