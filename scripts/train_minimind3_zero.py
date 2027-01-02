"""Run the catalog's official-tokenizer MiniMind-3 Zero BASE and SFT stages."""

import argparse
from array import array
import json
import math
from pathlib import Path
import time

from filelock import FileLock
from jinja2.sandbox import ImmutableSandboxedEnvironment
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint as recompute
from tokenizers import Tokenizer

from data.parquet.quality import sha256_file
from nanochat.config_catalog import DEFAULT_CATALOG
from nanochat.gpt import GPT
from scripts.experiment_config import ROOT, load_experiment
from scripts.fetch_training_corpora import resolve_minimind_training_sources
from scripts.minimind_eval import BASELINE_FILES


class JsonlRows(Dataset):
    def __init__(self, path):
        self.path = path
        self.offsets = array("Q")
        offset = 0
        with path.open("rb", buffering=8 * 1024 * 1024) as stream:
            for line in stream:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)
        self.stream = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self.stream is None:
            self.stream = self.path.open("rb")
        self.stream.seek(self.offsets[index])
        return json.loads(self.stream.readline())


def make_collator(tokenizer, template, stage, length, bos, eos, pad):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    assistant = encode(tokenizer.id_to_token(bos) + "assistant\n")
    end = encode(tokenizer.id_to_token(eos) + "\n")

    def row_tokens(row):
        if stage == "pretrain":
            tokens = [bos, *encode(row["text"])[:length - 2], eos]
            return tokens, tokens
        messages = []
        tools = None
        for item in row["conversations"]:
            message = dict(item)
            for key in ("tools", "tool_calls"):
                if isinstance(message.get(key), str) and message[key]:
                    message[key] = json.loads(message[key])
            if message.get("role") == "system" and message.get("tools"):
                tools = message["tools"]
            messages.append(message)
        if not messages:
            return [pad, pad], [-1, -1]
        text = template.render(messages=messages, tools=tools, add_generation_prompt=False)
        tokens = encode(text)[:length]
        labels = [-1] * len(tokens)
        index = 0
        while index < len(tokens):
            if tokens[index:index + len(assistant)] != assistant:
                index += 1
                continue
            start = index + len(assistant)
            stop = start
            while stop < len(tokens) and tokens[stop:stop + len(end)] != end:
                stop += 1
            index = min(stop + len(end), len(tokens))
            labels[start:index] = tokens[start:index]
        return tokens, labels

    def collate(rows):
        encoded = [row_tokens(row) for row in rows]
        width = max(1, max(len(tokens) for tokens, _ in encoded) - 1)
        x = torch.full((len(rows), width), pad, dtype=torch.long)
        y = torch.full_like(x, -1)
        for index, (tokens, labels) in enumerate(encoded):
            if len(tokens) > 1:
                x[index, :len(tokens) - 1] = torch.tensor(tokens[:-1])
                y[index, :len(tokens) - 1] = torch.tensor(labels[1:])
        return x, y, int((y != -1).sum())

    return collate


def save_state(path, model, optimizer, stage, step, updates, resolved, *, elapsed, finished):
    temporary = path.with_suffix(".partial")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), stage=stage,
                    step=step, updates=updates, experiment=resolved,
                    elapsed_seconds=elapsed, finished=finished), temporary)
    temporary.replace(path)


def training_loss(model, x, labels, targets):
    # Project only supervised positions. Recompute the vocabulary logits in
    # bounded chunks during backward to leave room for AdamW and accumulation.
    positions = (labels.flatten() != -1).nonzero(as_tuple=True)[0]
    x = x.cuda(non_blocking=True)
    positions = positions.cuda(non_blocking=True)
    labels = labels.cuda(non_blocking=True).flatten().index_select(0, positions)
    hidden = model(x, logits_mode="hidden").flatten(0, 1).index_select(0, positions)

    def cross_entropy(states, ids):
        return model._projected_ce(states, ids, "sum")

    return torch.stack([
        recompute(cross_entropy, states, ids, use_reentrant=False, preserve_rng_state=False)
        for states, ids in zip(hidden.split(2048), labels.split(2048), strict=True)
    ]).sum() / targets


def run_stage(stage, model, loader, resolved, output, *, probe, checkpoint=None):
    plan = resolved["training"]
    settings = plan["stages"][stage]
    opt = plan["optimizer"]
    high = settings["learning_rate"]
    if opt["name"] == "muon_adamw":
        optimizer = model.setup_optimizer(
            unembedding_lr=high, embedding_lr=high, adamw_matrix_lr=high,
            matrix_lr=settings["muon_learning_rate"], weight_decay=opt["weight_decay"],
            adamw_weight_decay=opt["weight_decay"], matrix_optimizer="muon",
        )
        for group in optimizer.param_groups:
            if group["kind"] == "adamw":
                group.update(betas=tuple(opt["betas"]), eps=opt["eps"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=high, betas=tuple(opt["betas"]),
                                      eps=opt["eps"], weight_decay=opt["weight_decay"], fused=True)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    optimizers = sorted({group.get("kind", "adamw") for group in optimizer.param_groups})
    accumulation = settings["gradient_accumulation"]
    completed = checkpoint["step"] if checkpoint else 0
    previous_elapsed = checkpoint.get("elapsed_seconds", 0) if checkpoint else 0
    updates = completed + math.ceil(len(loader) / accumulation)
    if checkpoint:
        if checkpoint["updates"] != updates:
            raise ValueError(f"{stage} checkpoint does not match the remaining training batches")
        optimizer.load_state_dict(checkpoint["optimizer"])
        del checkpoint
    start = time.monotonic()
    budget = settings.get("max_seconds")
    chunk_size = settings.get("device_chunk_size", settings["device_batch_size"])
    print(f"{stage}: rows={len(loader.dataset)} batches={len(loader)} updates={updates} "
          f"microbatch={settings['device_batch_size']} device_chunk={chunk_size} "
          f"accumulation={accumulation} optimizer={'+'.join(optimizers)} budget_s={budget}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for batch_index, (x, y, targets) in enumerate(loader):
        step, microstep = divmod(batch_index, accumulation)
        group_size = min(accumulation, len(loader) - step * accumulation)
        if targets:
            for host_x, host_y in zip(x.split(chunk_size), y.split(chunk_size), strict=True):
                chunk_targets = int((host_y != -1).sum())
                if not chunk_targets:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = training_loss(model, host_x, host_y, chunk_targets)
                weighted = loss * (chunk_targets / targets)
                (weighted / group_size).backward()
                losses.append(weighted.detach())
        if microstep + 1 != group_size:
            continue
        elapsed = previous_elapsed + time.monotonic() - start
        fraction = min(1.0, elapsed / budget) if budget else (completed + step) / max(1, updates - 1)
        floor = settings["final_learning_rate"] / high
        scale = floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2
        for group, initial_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            group["lr"] = initial_lr * scale
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += completed + 1
        elapsed = previous_elapsed + time.monotonic() - start
        finished = step == updates or (budget is not None and elapsed >= budget)
        if step in (1, 2) or step % 25 == 0 or finished:
            loss_value = torch.stack(losses).sum().item() / group_size if losses else float("nan")
            print(f"{stage}: step={step}/{updates} loss={loss_value:.5f} lr={high * scale:.8g} "
                  f"elapsed_s={elapsed:.1f} peak_reserved_mib={torch.cuda.max_memory_reserved() // 2**20}",
                  flush=True)
        losses.clear()
        if probe and step == 2:
            return
        if not probe and (step == 1 or step % 100 == 0 or finished):
            save_state(output / f"{stage}.pt", model, optimizer, stage, step, updates, resolved,
                       elapsed=elapsed, finished=finished)
        if finished:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", default="minimind3_64m_zero")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="Run two real optimizer updates per stage and exit")
    mode.add_argument("--resume", action="store_true", help="Resume the last saved optimizer update")
    args = parser.parse_args()
    resolved, config = load_experiment(DEFAULT_CATALOG, args.experiment)
    training = resolved["training"]
    stages = training["stages"]
    if (set(stages) != {"pretrain", "sft"} or any(item["epochs"] != 1 for item in stages.values())
            or [stages[key]["init_source"] for key in ("pretrain", "sft")] != ["random", "pretrain"]
            or training["scheduler"] != {"name": "cosine_decay", "warmup_ratio": 0.0}
            or training["optimizer"]["name"] not in ("adamw", "muon_adamw")
            or config.compute_dtype != "bfloat16"):
        raise ValueError("Expected a two-stage BF16 Zero recipe with cosine decay")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A local CUDA GPU with BF16 is required")
    dataset = resolved["dataset"]
    root = ROOT / dataset["root"]
    if args.probe:
        sources = {("base" if name == "pretrain" else name): root / relative
                   for name, relative in dataset["files"].items()}
    else:
        sources = resolve_minimind_training_sources(root, dataset["profile"])
        for stage, relative in dataset["files"].items():
            if sources["base" if stage == "pretrain" else stage] != (root / relative).resolve():
                raise ValueError(f"Unexpected source path for {stage}")
    tokenizer_path = ROOT / resolved["tokenizer"]["artifact"]
    template_path = root / "chat_template.jinja"
    for path, name in ((tokenizer_path, "tokenizer.json"), (template_path, "chat_template.jinja")):
        if sha256_file(path) != BASELINE_FILES[name]:
            raise ValueError(f"Official MiniMind-3 asset hash mismatch: {name}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    special = tuple(resolved["tokenizer"][f"{key}_token_id"] for key in ("bos", "eos", "pad"))
    if (tokenizer.get_vocab_size() != config.vocab_size
            or tuple(map(tokenizer.id_to_token, special[:2])) != ("<|im_start|>", "<|im_end|>")):
        raise ValueError("Tokenizer vocabulary or MiniMind role markers disagree with the catalog")
    environment = ImmutableSandboxedEnvironment()
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    template = environment.from_string(template_path.read_text(encoding="utf-8"))
    torch.manual_seed(training["seed"])
    with torch.device("cuda"):
        model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    if model.num_scaling_params()["total"] != resolved["expected_parameters"]:
        raise ValueError("Unexpected MiniMind model parameter count")

    def run():
        for stage, key in (("pretrain", "base"), ("sft", "sft")):
            torch.cuda.empty_cache()
            settings = stages[stage]
            rows = JsonlRows(sources[key])
            batch = settings["device_batch_size"]
            accumulation = settings["gradient_accumulation"]
            updates = math.ceil(math.ceil(len(rows) / batch) / accumulation)
            checkpoint = None
            path = args.output / f"{stage}.pt"
            if args.resume and path.is_file():
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if (checkpoint["stage"] != stage or checkpoint["experiment"] != resolved
                        or checkpoint["updates"] != updates or not 0 < checkpoint["step"] <= updates):
                    raise ValueError(f"Checkpoint does not match the active {stage} recipe")
                model.load_state_dict(checkpoint["model"])
                checkpoint.pop("model")
                if checkpoint.get("finished") or checkpoint["step"] == updates:
                    print(f"{stage}: already complete ({checkpoint['step']} updates)", flush=True)
                    continue
            completed = checkpoint["step"] if checkpoint else 0
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(training["seed"]))
            sampler = order[completed * batch * accumulation:].tolist()
            loader = DataLoader(rows, batch_size=batch, sampler=sampler, num_workers=4, pin_memory=True,
                                collate_fn=make_collator(tokenizer, template, stage, settings["max_seq_len"],
                                                         *special))
            run_stage(stage, model, loader, resolved, args.output, probe=args.probe, checkpoint=checkpoint)

    if args.probe:
        run()
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output / ".training.lock"), timeout=0):
            manifest = args.output / "experiment.json"
            if args.resume:
                if json.loads(manifest.read_text(encoding="utf-8")) != resolved:
                    raise ValueError("Existing run has a different experiment configuration")
                if (args.output / "sft.pt").is_file() and not (args.output / "pretrain.pt").is_file():
                    raise ValueError("SFT resume requires its BASE checkpoint")
            else:
                with manifest.open("x", encoding="utf-8") as stream:
                    json.dump(resolved, stream, ensure_ascii=False, indent=2)
            run()


if __name__ == "__main__":
    main()
