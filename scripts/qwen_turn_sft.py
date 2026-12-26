"""Single-GPU NF4 QLoRA. Supervise every assistant turn exactly once with its true history."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.qwen_runtime import (
    Workers,
    load_qwen,
    load_qwen_tokenizer,
    training_state,
)
from nanochat.training_routes.admission import (
    preference_prompt,
    read_jsonl_snapshot,
    required_text,
)
from nanochat.training_routes.encoding import encode_row


def examples(raw, tokenizer, limit):
    pairs = []
    for row in read_jsonl_snapshot(raw, "dialogue"):
        messages = row.get("messages")
        if (
            set(row) != {"messages"}
            or not isinstance(messages, list)
            or len(messages) < 2
            or not all(
                isinstance(m, dict) and set(m) == {"role", "content"} for m in messages
            )
            or messages[-1]["role"] != "assistant"
        ):
            raise ValueError(
                "Expected a complete dialogue ending in an assistant reply"
            )
        preference_prompt(messages[:-1])
        for i, m in enumerate(messages):
            content = required_text(m["content"], "content")
            content.encode("utf-8")
            if set(tokenizer.encode(content, add_special_tokens=False)).intersection(
                tokenizer.all_special_ids
            ):
                raise ValueError("Control token in dialogue")
            if m["role"] == "assistant":
                (pair,) = next(
                    encode_row(
                        {"messages": messages[: i + 1]}, "distill", tokenizer, limit
                    )
                )
                pairs.append(pair)
    if not pairs:
        raise ValueError("No assistant targets")
    return pairs


def _base_identity(root):
    from data.parquet.quality import sha256_file

    paths = [
        root / "config.json",
        root / "tokenizer.json",
        root / "tokenizer_config.json",
        *sorted(root.glob("*.safetensors")),
    ]
    if len(paths) == 3:
        raise ValueError("Expected local safetensors")
    return {p.name: sha256_file(p) for p in paths}


def train(model_dir, data, out, *, steps, limit=512, resume=None):
    if steps < 1 or limit < 1 or not torch.cuda.is_bf16_supported():
        raise ValueError(
            "Positive steps and context and a BF16 CUDA device are required"
        )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    device = torch.device("cuda:0")
    worker = Workers(device)
    if worker.size != 1:
        raise ValueError("Single GPU only")
    source = model_dir.resolve(strict=True)
    raw = data.read_bytes()
    tok = load_qwen_tokenizer(source)
    turns = examples(raw, tok, limit)
    contract = {
        "mode": "nf4",
        "model": str(source),
        "base_files": _base_identity(source),
        "sft_sha256": sha256(raw).hexdigest(),
        "max_length": limit,
        "protocol": "assistant-prefix-v1",
    }
    torch.manual_seed(42)
    first = 0
    if resume is not None:
        state = training_state(resume)
        if (
            any(state.get(k) != v for k, v in contract.items())
            or not 0 < state["step"] < steps
        ):
            raise ValueError("Base weights, input, protocol or resumed steps mismatch")
        first = state["step"]
        model, _, _ = load_qwen(resume, first, device, "train", "sdpa")
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            dtype=torch.bfloat16,
            quantization_config=quant,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
            ),
        )
    if limit > model.config.max_position_embeddings or not model.is_loaded_in_4bit:
        raise ValueError("Unexpected model context or precision")
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise ValueError("Only LoRA parameters should be trainable")
    opt = torch.optim.AdamW(trainable.values(), lr=1e-4, weight_decay=0.0)
    if resume is not None:
        worker.restore(state, opt)
        if not opt.state or any(s["step"].item() != first for s in opt.state.values()):
            raise ValueError("Inconsistent optimizer step")
    log = []
    model.train()
    for i in range(first, steps):
        ids, targets = turns[i % len(turns)]
        x = torch.tensor([ids], device=device)
        y = torch.tensor(targets, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(input_ids=x, use_cache=False).logits[0]
            loss = F.cross_entropy(logits.float(), y, ignore_index=-100)
        if not loss.isfinite():
            raise ValueError("Non-finite turn loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            trainable.values(), 1.0, error_if_nonfinite=True
        )
        before = [p.detach().clone() for p in trainable.values()]
        opt.step()
        with torch.no_grad():
            delta = torch.stack(
                [
                    (v - old).float().norm()
                    for v, old in zip(trainable.values(), before, strict=True)
                ]
            ).norm()
            moments = torch.stack(
                [
                    s[k].isfinite().all()
                    for s in opt.state.values()
                    for k in ("exp_avg", "exp_avg_sq")
                ]
            )
            if not (
                grad > 0
                and delta.isfinite()
                and delta > 0
                and moments.all()
                and len(opt.state) == len(trainable)
                and all(s["step"].item() == i + 1 for s in opt.state.values())
            ):
                raise ValueError("Invalid adapter update")
        log.append(
            {
                "step": i + 1,
                "assistant_turn": i % len(turns),
                "loss": loss.item(),
                "targets": sum(t != -100 for t in targets),
                "grad_norm": grad.item(),
                "delta": delta.item(),
            }
        )
    if _base_identity(source) != contract["base_files"] or data.read_bytes() != raw:
        raise ValueError("Source changed before publication")
    out.mkdir(exist_ok=True, parents=True)
    worker.save(out, model, tok, opt, step=steps, **contract)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out", "resume"):
        parser.add_argument("--" + key, type=Path, required=key != "resume")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--limit", type=int, default=512)
    a = parser.parse_args()
    print(
        json.dumps(
            train(a.model, a.data, a.out, steps=a.steps, limit=a.limit, resume=a.resume)
        )
    )


if __name__ == "__main__":
    main()
