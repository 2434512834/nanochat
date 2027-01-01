"""Compare a native checkpoint with an official MiniMind-3 Dense baseline."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path

import torch

from data.parquet.quality import sha256_file
from nanochat.chat_protocol import chat_protocol_record
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.training_routes.admission import parse_training_row

BASELINE = "jingyaogong/minimind-3"
BASELINE_REVISION = "f92512d4cd6142fa9acc0d6022375049a8974bf6"
ZERO_BASELINE = "jingyaogong/minimind-3-pytorch"
ZERO_REVISION = "166b173067fd30451e9bebc8cfaccb80c92755cc"
ZERO_SHA256 = "7712add52ebd96be7df8dc69418a2638663f0621d8305196788483ac5e716b2a"
BASELINE_FILES = {
    "chat_template.jinja": "97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711",
    "config.json": "efcfa39ede9bbb5b64ded2bb90969e4b840f0f9e1e36725d386acb7eca1c6d05",
    "generation_config.json": "3ee3cbe9acb55059b37a4e90bb843812eb86f70c5ebea404f137cd9c80127870",
    "model.safetensors": "3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8",
    "special_tokens_map.json": "f85ecedc16cf0083242e21ac2ef23ac613153b71240c7d2ab61de24f085d2db9",
    "tokenizer_config.json": "04ae7620b9cf93fd2d6fbf94936b0c3c4be65f30cd6ef6fa8741baac986525d1",
    "tokenizer.json": "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668",
}
TASKS = ("ceval-valid", "cmmlu", "arc_easy", "piqa", "openbookqa", "hellaswag", "social_iqa")


def load_baseline(profile, directory, weights, device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if profile == "zero":
        if weights is None or not weights.is_file() or sha256_file(weights) != ZERO_SHA256:
            raise ValueError("Zero requires the pinned official full_sft_zero_768.pth")
    elif weights is not None:
        raise ValueError("--baseline-weights only applies to the official Zero checkpoint")

    names = BASELINE_FILES.keys() - ({"model.safetensors"} if profile == "zero" else set())
    if directory is None:
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(BASELINE, revision=BASELINE_REVISION, allow_patterns=sorted(names)))
    for name in sorted(names):
        path = directory / name
        if not path.is_file() or sha256_file(path) != BASELINE_FILES[name]:
            raise ValueError(f"MiniMind snapshot differs from the pinned release: {name}")
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=False, local_files_only=True)
    if profile == "zero":
        # The official Dense converter uses the Qwen3 layout and a strict state-dict load.
        config = AutoConfig.from_pretrained(directory, trust_remote_code=False, local_files_only=True)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False, torch_dtype=torch.float32)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(directory, trust_remote_code=False, use_safetensors=True,
                                                     local_files_only=True, torch_dtype=torch.float32)
    metadata = dict(baseline_profile=profile, baseline=ZERO_BASELINE if profile == "zero" else BASELINE,
                    baseline_revision=ZERO_REVISION if profile == "zero" else BASELINE_REVISION,
                    baseline_weights_sha256=ZERO_SHA256 if profile == "zero" else BASELINE_FILES["model.safetensors"],
                    baseline_tokenizer_revision=BASELINE_REVISION,
                    baseline_tokenizer_sha256=BASELINE_FILES["tokenizer.json"],
                    baseline_template_sha256=BASELINE_FILES["chat_template.jinja"])
    return model.to(device).eval(), tokenizer, metadata


def _completion_prefix(tokenizer, messages, final_prefix=False):
    if final_prefix:
        ids = tokenizer.render_for_completion({"messages": messages})
        return ids + tokenizer.encode(messages[-1]["content"])
    return tokenizer.render_for_completion({"messages": [*messages, {"role": "assistant", "content": ""}]})


def _native_lm(model, tokenizer, digest, device, capacity):
    from lm_eval.api.model import LM

    marker = "\0nanochat:"

    class NativeLM(LM):
        @property
        def tokenizer_name(self):
            return digest

        def chat_template(self, chat_template=False):
            return chat_protocol_record()["protocol_sha256"] if chat_template else None

        def apply_chat_template(self, chat_history, add_generation_prompt=True):
            # Carry the chat turns to the native template, without passing its
            # special-token IDs through another tokenizer's text format.
            return marker + json.dumps([chat_history, not add_generation_prompt], ensure_ascii=False)

        @torch.inference_mode()
        def loglikelihood(self, requests, disable_tqdm=False):
            results = []
            for request in requests:
                context, continuation = request.args
                if context.startswith(marker):
                    raw = context[len(marker):]
                    (messages, final_prefix), end = json.JSONDecoder().raw_decode(raw)
                    prefix = _completion_prefix(tokenizer, messages, final_prefix)
                    prefix += tokenizer.encode(raw[end:])
                    target = tokenizer.encode(continuation)
                else:
                    # Match the harness's whitespace convention for raw text.
                    stripped = context.rstrip()
                    joint = tokenizer.encode(context + continuation)
                    split = len(tokenizer.encode(stripped))
                    prefix, target = joint[:split], joint[split:]
                    if not prefix:
                        prefix = [tokenizer.get_bos_token_id()]
                if not target:
                    results.append((0.0, True))
                    continue
                if len(target) > capacity:
                    raise ValueError("A benchmark continuation exceeds the common context limit")
                sequence = prefix + target
                self.truncated += len(sequence) - 1 > capacity
                inputs = torch.tensor([sequence[-capacity-1:-1]], device=device)
                output = model(inputs)[0, -len(target):].float()
                expected = torch.tensor(target, device=device)
                total = output.log_softmax(-1).gather(1, expected[:, None]).sum()
                results.append((float(total), bool(output.argmax(-1).equal(expected))))
            return results

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise ValueError("This entry point supports the multiple-choice benchmark tasks")

        def generate_until(self, requests, disable_tqdm=False):
            raise ValueError("Use the dialogue mode for generation")

    lm = NativeLM()
    lm.truncated = 0
    return lm


def benchmark(args, model, tokenizer, metadata, official, official_tok, device, capacity):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    native = _native_lm(model, tokenizer, metadata["tokenizer"]["sha256"], device, capacity)
    baseline = HFLM(pretrained=official, tokenizer=official_tok, max_length=capacity,
                    batch_size=args.batch_size, device=str(device))
    options = dict(tasks=args.tasks, limit=args.limit, num_fewshot=args.num_fewshot,
                   apply_chat_template=True, log_samples=True, bootstrap_iters=1000)
    current, reference = [simple_evaluate(model=runner, **options) for runner in (native, baseline)]
    paired = paired_accuracy(current["samples"], reference["samples"])
    return dict(lm_eval=version("lm_eval"), tasks=args.tasks, limit=args.limit, num_fewshot=args.num_fewshot,
                context=capacity, native_truncated_requests=native.truncated,
                nanochat=current["results"], minimind=reference["results"], paired_accuracy=paired)


def paired_accuracy(current, reference):
    if current.keys() != reference.keys():
        raise ValueError("Benchmark tasks differ between models")
    paired = {}
    for task, records in current.items():
        other = reference[task]
        if ([(r["doc_id"], r["doc_hash"]) for r in records] !=
                [(r["doc_id"], r["doc_hash"]) for r in other]):
            raise ValueError(f"Benchmark inputs differ for {task}")
        metrics = {}
        for name in ("acc", "acc_norm"):
            scores = [(left.get(name), right.get(name)) for left, right in zip(records, other, strict=True)]
            if scores and all(left in (0, 1) and right in (0, 1) for left, right in scores):
                local_only = sum(left > right for left, right in scores)
                reference_only = sum(right > left for left, right in scores)
                metrics[name] = dict(n=len(scores), nanochat_only=local_only, minimind_only=reference_only,
                                     difference=(local_only - reference_only) / len(scores))
        if metrics:
            paired[task] = metrics
    return paired


@torch.inference_mode()
def dialogue(args, model, tokenizer, official, official_tok, device, capacity):
    from nanochat.engine import Engine
    from eval.fixed_scoring import collect_generation

    engine = Engine(model, tokenizer)
    eos = official.generation_config.eos_token_id
    if eos is None:
        eos = official_tok.eos_token_id
    if eos is None:
        raise ValueError("MiniMind baseline is missing an EOS token")
    stop_tokens = {eos} if isinstance(eos, int) else set(eos)
    pad = official_tok.pad_token_id
    if pad is None:
        pad = min(stop_tokens)
    rows, seen, finishes = [], set(), Counter()
    with args.dialogue.open("rb") as stream:
        for raw in stream:
            row = parse_training_row(raw)
            example_id = row["id"]
            if not isinstance(example_id, str) or not example_id or example_id in seen:
                raise ValueError("Dialogue case IDs must be nonempty and unique")
            seen.add(example_id)
            messages = row["messages"]
            native_prompt = _completion_prefix(tokenizer, messages)
            official_prompt = official_tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            ).to(device)
            if max(len(native_prompt), official_prompt.shape[-1]) + args.output_tokens > capacity:
                raise ValueError(f"Dialogue {example_id} exceeds the common context and output budget")
            native_result = collect_generation(engine, native_prompt, tokenizer, max_tokens=args.output_tokens,
                                               enable_tools=False)
            generated = official.generate(input_ids=official_prompt, attention_mask=torch.ones_like(official_prompt),
                                          max_new_tokens=args.output_tokens, do_sample=False,
                                          eos_token_id=eos, pad_token_id=pad)
            tail = generated[0, official_prompt.shape[-1]:].tolist()
            stop = "eos" if tail and tail[-1] in stop_tokens else "length"
            for name, reason in (("nanochat", native_result["finish_reason"]), ("minimind", stop)):
                finishes[f"{name}/{reason}"] += 1
            rows.append(dict(id=example_id, messages=messages,
                             criteria=row.get("criteria"), nanochat=native_result,
                             minimind={"completion": official_tok.decode(tail, skip_special_tokens=True),
                                       "generated_tokens": len(tail), "finish_reason": stop}))
    if not rows:
        raise ValueError("No dialogue cases")
    return dict(context=capacity, output_tokens=args.output_tokens, finishes=finishes, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--baseline", choices=("full", "zero"), default="full")
    parser.add_argument("--baseline-dir", type=Path, help="Local copy of the pinned MiniMind snapshot")
    parser.add_argument("--baseline-weights", type=Path, help="Pinned official .pth file for --baseline zero")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=768)
    parser.add_argument("--dialogue", type=Path, help="Compare greedy completions on local JSONL messages")
    parser.add_argument("--output-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists() or min(args.context, args.output_tokens) < 1:
        parser.error("Use a new output path and positive context and output budgets")
    device = torch.device(args.device)
    try:
        official, official_tok, baseline = load_baseline(args.baseline, args.baseline_dir,
                                                        args.baseline_weights, device)
    except ValueError as error:
        parser.error(str(error))
    precision = resolve_precision_policy(device, "float32", strict_fp32=True)
    model, tokenizer, metadata = build_model(args.checkpoint, args.step, device, "eval", attention_backend="sdpa",
                                             precision_policy=precision)
    capacity = min(args.context, model.config.sequence_len)
    report = (dialogue(args, model, tokenizer, official, official_tok, device, capacity) if args.dialogue
              else benchmark(args, model, tokenizer, metadata, official, official_tok, device, capacity))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(dict(nanochat_checkpoint=metadata["checkpoint_id"],
                       nanochat_tokenizer_sha256=metadata["tokenizer"]["sha256"],
                       evaluation_precision="float32", **baseline, **report),
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
