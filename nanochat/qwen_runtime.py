"""Shared Qwen checkpoint and torchrun support. HF dependencies are lazy."""
import hashlib
import json
import logging
import os
import pickle
import re
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class Workers:
    def __init__(self, device):
        self.device = device
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.size = dist.get_world_size() if dist.is_initialized() else 1

    def wrap(self, model):
        if self.size == 1:
            return model
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=devices, broadcast_buffers=False,
                                       gradient_as_bucket_view=True)

    def gather(self, value):
        if self.size == 1:
            return [value]
        values = [None] * self.size
        dist.all_gather_object(values, value)
        return values

    def mean(self, value):
        result = value.detach().float().clone()
        if self.size > 1:
            dist.all_reduce(result)
            result /= self.size
        return result

    def indices(self, step, count, batch):
        start = (step*self.size + self.rank)*batch
        return [(start+j) % count for j in range(batch)]

    def rng(self):
        return dict(rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda" else None)

    def restore(self, state, opt):
        if state.get("world_size", 1) != self.size:
            raise ValueError("Checkpoint world size changed")
        rng = state["workers"][self.rank] if "workers" in state else state
        if (rng["cuda"] is None) != (self.device.type == "cpu"):
            raise ValueError("Checkpoint device type changed")
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(rng["rng"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state(rng["cuda"], self.device)

    def save(self, output, module, tok, opt, **meta):
        workers = self.gather(self.rng())
        dest = output / f"step-{meta['step']}"
        error = [None]
        if self.rank == 0:
            try:
                if dest.exists():
                    raise FileExistsError(dest)
                with tempfile.TemporaryDirectory(dir=output) as tmp:
                    module.save_pretrained(tmp)
                    tok.save_pretrained(tmp)
                    info = dict(meta, world_size=self.size, checkpoint_id=uuid.uuid4().hex, format_version=1)
                    torch.save(dict(info, optimizer=opt.state_dict(), workers=workers), Path(tmp)/"training.pt")
                    info["files"] = _inventory(Path(tmp))
                    (Path(tmp)/"nanochat_qwen.json").write_text(json.dumps(info, indent=2))
                    Path(tmp).rename(dest)
            except Exception as exc:
                if self.size == 1:
                    raise
                error[0] = str(exc)
        if self.size > 1:
            dist.broadcast_object_list(error, src=0)
            if error[0] is not None:
                raise RuntimeError(f"Failed to publish {dest}: {error[0]}")


@contextmanager
def distributed(device_type):
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cpu")
    if device_type == "cuda":
        if local >= torch.cuda.device_count():
            raise ValueError("torchrun needs one visible GPU per local CUDA worker")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    own = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if own:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield Workers(device)
    finally:
        if own:
            dist.destroy_process_group()


def _inventory(path):
    files = {}
    for file in sorted(path.rglob("*")):
        if file.is_file() and file != path/"nanochat_qwen.json":
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    digest.update(chunk)
            files[file.relative_to(path).as_posix()] = digest.hexdigest()
    return files


def training_state(path):
    path = Path(path)
    marker = path/"nanochat_qwen.json"
    info = json.loads(marker.read_text()) if marker.exists() else {}
    if not isinstance(info, dict):
        raise ValueError(f"Invalid metadata in {path}")
    if "format_version" in info:
        if info["format_version"] != 1 or info.get("files") != _inventory(path):
            raise ValueError(f"Checkpoint file integrity mismatch in {path}")
    state = torch.load(path/"training.pt", weights_only=True, map_location="cpu", mmap=True)
    if not isinstance(state, dict) or not isinstance(state.get("step"), int):
        raise ValueError(f"Invalid training state in {path}")
    if "checkpoint_id" in state and ("files" not in info or "format_version" not in info):
        raise ValueError(f"Missing checkpoint manifest in {path}")
    if re.fullmatch(r"step-\d+", path.name) and int(path.name[5:]) != state["step"]:
        raise ValueError(f"Checkpoint directory step mismatch in {path}")
    for key, value in info.items():
        if key != "files" and state.get(key) != value:
            raise ValueError(f"Checkpoint {key} mismatch in {path}")
    return state


def _validate_model(path):
    adapter = (path/"adapter_config.json").is_file()
    config = path/("adapter_config.json" if adapter else "config.json")
    if not config.is_file() or not isinstance(json.loads(config.read_text()), dict):
        raise ValueError(f"Missing model configuration in {path}")
    if not any((path/f).is_file() for f in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        raise ValueError(f"Missing tokenizer in {path}")
    names = ("adapter_model.safetensors", "adapter_model.bin") if adapter else ("model.safetensors", "pytorch_model.bin")
    if not any((path/name).is_file() and (path/name).stat().st_size for name in names):
        index = next((path/(name+".index.json") for name in names if (path/(name+".index.json")).is_file()), None)
        shards = json.loads(index.read_text()).get("weight_map", {}) if index else {}
        if not shards or not all((path/f).is_file() for f in set(shards.values())):
            raise ValueError(f"Missing model weights in {path}")
    if (path/"nanochat_qwen.json").exists() or (path/"training.pt").exists():
        training_state(path)


def resolve_qwen(directory, step):
    """Recognize direct Qwen HF directories and step-N runs only."""
    root = Path(directory)
    if not root.is_dir() or (root/"tokenizer.pkl").exists():
        return None
    if step is not None and (root/f"meta_{step:06d}.json").exists():
        return None
    def recognized(path):
        if (path/"nanochat_qwen.json").is_file():
            return True
        for filename in ("config.json", "adapter_config.json"):
            if (path/filename).is_file():
                try:
                    info = json.loads((path/filename).read_text())
                except (ValueError, OSError):
                    return False
                if not isinstance(info, dict):
                    return False
                return (info.get("model_type") in ("qwen2", "qwen3") or
                        "qwen" in str(info.get("base_model_name_or_path", "")).lower())
        return False

    if recognized(root):
        _validate_model(root)
        return root
    if step is not None:
        candidate = root/f"step-{step}"
        if recognized(candidate):
            _validate_model(candidate)
            return candidate
        return None
    candidates = sorted((d for d in root.glob("step-*") if re.fullmatch(r"step-\d+", d.name)
                         and recognized(d)), key=lambda d: int(d.name[5:]), reverse=True)
    for candidate in candidates:
        try:
            _validate_model(candidate)
            return candidate
        except (ValueError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            logging.warning("Skipping invalid Qwen checkpoint %s: %s", candidate, exc)
    if candidates:
        raise ValueError(f"No complete Qwen checkpoints in {root}")
    return None


def load_qwen_tokenizer(source):
    from transformers import AutoTokenizer
    # Older Transformers may mistake a locally saved Qwen tokenizer for Mistral.
    # Preserve its native pre-tokenizer without changing other tokenizer families.
    config = Path(source) / "tokenizer_config.json"
    options = {}
    if config.is_file():
        family = json.loads(config.read_text(encoding="utf-8")).get("tokenizer_class", "")
        if family in ("Qwen2Tokenizer", "Qwen2TokenizerFast", "Qwen3Tokenizer", "Qwen3TokenizerFast"):
            options["fix_mistral_regex"] = False
    return AutoTokenizer.from_pretrained(source, local_files_only=True, **options)


def load_qwen(path, step, device, phase, attention_backend=None):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    device = torch.device(device)
    marker = path/"nanochat_qwen.json"
    info = json.loads(marker.read_text()) if marker.exists() else {}
    if not info and (path/"training.pt").exists():
        state = training_state(path)
        info = {k: state[k] for k in ("step", "model", "mode") if k in state}
    actual = info.get("step", int(path.name[5:]) if re.fullmatch(r"step-\d+", path.name) else 0)
    if step is not None and step != actual:
        raise ValueError(f"Qwen checkpoint step {actual} does not match {step}")
    adapter = (path/"adapter_config.json").exists()
    source = path
    if adapter:
        source = info.get("model") or json.loads((path/"adapter_config.json").read_text())["base_model_name_or_path"]
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    if attention_backend not in (None, "auto", "sdpa"):
        raise ValueError("Qwen supports auto or sdpa attention")
    if attention_backend == "sdpa":
        kwargs["attn_implementation"] = "sdpa"
    if device.type == "cuda":
        kwargs["device_map"] = {"": device.index if device.index is not None else torch.cuda.current_device()}
    mode = info.get("mode", "bf16")
    if mode in ("nf4", "fp4"):
        if device.type != "cuda":
            raise ValueError("QLoRA requires CUDA")
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type=mode, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    if adapter:
        from peft import PeftModel, prepare_model_for_kbit_training
        if mode in ("nf4", "fp4"):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = PeftModel.from_pretrained(model, path, is_trainable=phase=="train", local_files_only=True)
    if mode == "fp8" and device.type == "cuda":
        from nanochat.fp8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda layer, name:
            name != "lm_head" and layer.in_features % 16 == layer.out_features % 16 == 0)
    tok = load_qwen_tokenizer(path)
    return model.train(phase == "train"), tok, dict(info, architecture="qwen", step=actual, mode=mode)
