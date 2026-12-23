"""Optional offline generation control. The reader consumes only a blinded prompt export."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch

NAME = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def unpack(tokens, eos):
    for i, token in enumerate(tokens):
        if token in eos:
            return tokens[:i], "end", i + 1
    return tokens, "budget", len(tokens)


@torch.inference_mode()
def generate(spec, batch_size):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, __version__

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This control requires CUDA BF16")
    if spec["temperature"] != 0 or spec["tools"] or batch_size <= 0:
        raise ValueError("Requires positive batch, greedy decoding and no tools")
    torch.manual_seed(spec["seed"])
    args = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(NAME, padding_side="left", **args)
    net = (
        AutoModelForCausalLM.from_pretrained(
            NAME, dtype=torch.bfloat16, use_safetensors=True, attn_implementation="sdpa", **args
        )
        .cuda()
        .eval()
    )
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=spec["max_new_tokens"],
        eos_token_id=net.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    answers = []
    tasks = spec["questions"]
    for start in range(0, len(tasks), batch_size):
        group = tasks[start : start + batch_size]
        rendered = [
            tok.apply_chat_template(
                q["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for q in group
        ]
        x = tok(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        width = x.input_ids.size(-1)
        if width + cfg.max_new_tokens > net.config.max_position_embeddings:
            raise ValueError("Prompt exceeds context")
        before = torch.cuda.get_rng_state()
        generated = (
            net.generate(
                **x, generation_config=cfg, do_sample=False, use_model_defaults=False, num_beams=1
            )[:, width:]
            .cpu()
            .tolist()
        )
        if not torch.equal(before, torch.cuda.get_rng_state()):
            raise RuntimeError("Unexpected random sampling during greedy inference")
        for q, tokens in zip(group, generated, strict=True):
            content, stop, spent = unpack(tokens, cfg.eos_token_id)
            answers.append(
                dict(
                    suite=q["suite"],
                    id=q["id"],
                    prediction=tok.decode(
                        content, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    stop=stop,
                    tokens_with_eos=spent,
                )
            )
        print(len(answers), "of", len(tasks), flush=True)
    return dict(
        model_version=NAME + "@" + REVISION,
        generated_at=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=spec["protocol_sha256"],
        answers=answers,
        batch=batch_size,
        thinking=False,
        sampling=False,
        cuda_rng_unchanged=True,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = json.loads(args.questions.read_bytes())
    stamp = spec.pop("protocol_sha256")
    if (
        hashlib.sha256(
            json.dumps(spec, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()
        != stamp
    ):
        raise ValueError("Protocol changed")
    result = generate(dict(spec, protocol_sha256=stamp), args.batch)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
