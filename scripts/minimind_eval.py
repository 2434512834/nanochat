"""Compare a native checkpoint with an official MiniMind-3 Dense baseline."""

import argparse
from collections import Counter
import hashlib
from importlib.util import find_spec
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import torch

from data.parquet.quality import raw_hash, sha256_file
from nanochat.agent.inference import report_file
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
TASK_DIRECTORIES = {
    "ceval-valid": "ceval", "cmmlu": "cmmlu", "arc_easy": "arc", "piqa": "piqa",
    "openbookqa": "openbookqa", "hellaswag": "hellaswag", "social_iqa": "siqa",
}
TASKS = tuple(TASK_DIRECTORIES)
EVALUATION_PROTOCOL = "minimind-compare-v3"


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


def _completion_prefix(tokenizer, messages):
    return tokenizer.render_for_completion({"messages": [*messages, {"role": "assistant", "content": ""}]})


def _encode_boundary(encode, context, continuation):
    """Condition on the complete prompt, including its template's trailing whitespace."""
    prefix = encode(context)
    if not continuation:
        return prefix, [], False
    joint = encode(context + continuation)
    fallback = joint[:len(prefix)] != prefix
    target = encode(continuation) if fallback else joint[len(prefix):]
    if not target:
        raise ValueError("Nonempty benchmark continuation produced no target tokens")
    return prefix, target, fallback


def _native_lm(model, tokenizer, digest, device, capacity, default_output_tokens=256, *, batch_size=1):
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

        def _context_parts(self, context):
            if not context.startswith(marker):
                return [], context
            raw = context[len(marker):]
            (messages, final_prefix), end = json.JSONDecoder().raw_decode(raw)
            if final_prefix:
                prefix = tokenizer.render_for_completion({"messages": messages})
                return prefix, messages[-1]["content"] + raw[end:]
            return _completion_prefix(tokenizer, messages), raw[end:]

        def _score_tokens(self, requests):
            results = [(0.0, True)] * len(requests)
            by_input = {}
            bos = tokenizer.get_bos_token_id()
            for index, (prefix, target) in enumerate(requests):
                if not target:
                    continue
                if len(target) > capacity:
                    raise ValueError("A benchmark continuation exceeds the common context limit")
                sequence = (prefix or [bos]) + target
                self.truncated += len(sequence) - 1 > capacity
                # Multiple one-token choices have the same prediction input.
                inputs = tuple(sequence[-capacity-1:-1])
                by_input.setdefault(inputs, []).append((index, target))

            groups = sorted(by_input.items(), key=lambda item: len(item[0]), reverse=True)
            project = getattr(model, "_project_logits", None)
            for start in range(0, len(groups), batch_size):
                batch = groups[start:start + batch_size]
                width = len(batch[0][0])
                # Right padding cannot affect the causal logits of real tokens.
                ids = torch.tensor([inputs + (bos,) * (width - len(inputs)) for inputs, _ in batch],
                                   device=device)
                spans = [max(len(target) for _, target in choices) for _, choices in batch]
                states = model(ids, logits_mode="hidden") if callable(project) else model(ids)
                selected = torch.cat([states[row, len(inputs) - size:len(inputs)]
                                      for row, ((inputs, _), size) in enumerate(zip(batch, spans, strict=True))])
                del states
                output = (project(selected) if callable(project) else selected).float()
                log_probs = output.log_softmax(-1)
                greedy = output.argmax(-1)

                positions, expected, choices = [], [], []
                end = 0
                for (_, group), span in zip(batch, spans, strict=True):
                    end += span
                    for index, target in group:
                        choices.append((index, len(expected), len(target)))
                        positions.extend(range(end - len(target), end))
                        expected.extend(target)
                positions = torch.tensor(positions, device=device)
                expected = torch.tensor(expected, device=device)
                scores = log_probs[positions, expected].tolist()
                matches = (greedy[positions] == expected).tolist()
                for index, offset, size in choices:
                    total = math.fsum(scores[offset:offset + size])
                    if not math.isfinite(total):
                        raise ValueError("A benchmark continuation produced a nonfinite log-likelihood")
                    results[index] = total, all(matches[offset:offset + size])
            return results

        @torch.inference_mode()
        def loglikelihood(self, requests, disable_tqdm=False):
            scored = []
            contexts = {}
            for request in requests:
                context, continuation = request.args
                if context not in contexts:
                    contexts[context] = self._context_parts(context)
                prefix, suffix = contexts[context]
                suffix_tokens, target, fallback = _encode_boundary(tokenizer.encode, suffix, continuation)
                self.boundary_fallbacks += fallback
                scored.append((prefix + suffix_tokens if suffix_tokens else prefix, target))
            return self._score_tokens(scored)

        @torch.inference_mode()
        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

            results = []
            for request in requests:
                text, = request.args
                windows = get_rolling_token_windows(tokenizer.encode(text), tokenizer.get_bos_token_id(), capacity, 1)
                scores = self._score_tokens(list(map(make_disjoint_window, windows)))
                results.append(math.fsum(score for score, _ in scores))
            return results

        @torch.inference_mode()
        def generate_until(self, requests, disable_tqdm=False):
            from lm_eval.models.utils import normalize_gen_kwargs
            from eval.fixed_scoring import collect_generation
            from nanochat.engine import Engine

            results = []
            if requests and self.engine is None:
                self.engine = Engine(model, tokenizer)
            for request in requests:
                context, gen_kwargs = request.args
                options = normalize_gen_kwargs(gen_kwargs, default_output_tokens)
                output_tokens = options.pop("max_gen_toks")
                stops = options.pop("until")
                if stops == [None]:
                    stops = []
                if any(not isinstance(stop, str) or not stop for stop in stops):
                    raise ValueError("Benchmark stops must be nonempty strings")
                if options.pop("do_sample") is not False or options.pop("temperature", 0.0) != 0.0:
                    raise ValueError("MiniMind generation comparison requires greedy decoding")
                if options:
                    raise ValueError(f"Unsupported benchmark generation options: {', '.join(sorted(options))}")
                if not 0 < output_tokens < capacity:
                    raise ValueError("Benchmark generation budget must leave at least one context token")
                prefix, suffix = self._context_parts(context)
                prompt = prefix + tokenizer.encode(suffix) or [tokenizer.get_bos_token_id()]
                max_prompt = capacity - output_tokens
                self.generation_truncated_prompts += len(prompt) > max_prompt
                result = collect_generation(self.engine, prompt[-max_prompt:], tokenizer, max_tokens=output_tokens,
                                            enable_tools=False, temperature=0.0)
                completion = result["completion"]
                stop_offsets = [offset for stop in stops if (offset := completion.find(stop)) >= 0]
                self.generation_finishes[result["finish_reason"]] += 1
                self.generation_text_stops += bool(stop_offsets)
                results.append(completion[:min(stop_offsets)] if stop_offsets else completion)
            return results

    lm = NativeLM()
    lm.truncated = 0
    lm.boundary_fallbacks = 0
    lm.generation_truncated_prompts = 0
    lm.generation_text_stops = 0
    lm.generation_finishes = Counter()
    lm.engine = None
    return lm


def _baseline_lm(model, tokenizer, device, capacity, batch_size, default_output_tokens):
    from lm_eval.models.huggingface import HFLM

    class BaselineLM(HFLM):
        @property
        def max_gen_toks(self):
            return default_output_tokens

        def loglikelihood(self, requests, disable_tqdm=False):
            results, scored, indexes = [], [], []
            for request in requests:
                context, continuation = request.args
                if not continuation:
                    results.append((0.0, True))
                    continue
                prefix, target, fallback = _encode_boundary(
                    lambda value: self.tok_encode(value, add_special_tokens=False), context, continuation,
                )
                prefix = prefix or [self.prefix_token_id]
                if len(target) > capacity:
                    raise ValueError("A benchmark continuation exceeds the common context limit")
                self.boundary_fallbacks += fallback
                self.truncated += len(prefix) + len(target) - 1 > capacity
                indexes.append(len(results))
                results.append(None)
                scored.append(((context, continuation), prefix, target))
            if scored:
                answers = self._loglikelihood_tokens(scored, disable_tqdm=disable_tqdm)
                for index, answer in zip(indexes, answers, strict=True):
                    results[index] = answer
            return results

    baseline = BaselineLM(pretrained=model, tokenizer=tokenizer, max_length=capacity,
                          batch_size=batch_size, device=str(device))
    baseline.truncated = 0
    baseline.boundary_fallbacks = 0
    return baseline


def benchmark(args, model, tokenizer, metadata, official, official_tok, device, capacity):
    from lm_eval import simple_evaluate
    from lm_eval import tasks as task_configs

    native = _native_lm(model, tokenizer, metadata["tokenizer"]["sha256"], device, capacity, args.output_tokens,
                        batch_size=args.batch_size)
    baseline = _baseline_lm(official, official_tok, device, capacity, args.batch_size, args.output_tokens)
    task_paths = [Path(task_configs.__file__).parent / TASK_DIRECTORIES[name]
                  for name in args.tasks if name in TASK_DIRECTORIES]
    # Avoid indexing unrelated lm-eval configs, which is expensive on mounted filesystems.
    restricted = len(task_paths) == len(args.tasks) and all(path.is_dir() for path in task_paths)
    task_manager = task_configs.TaskManager(include_defaults=not restricted,
                                            include_path=task_paths if restricted else None)
    options = dict(tasks=args.tasks, limit=args.limit, num_fewshot=args.num_fewshot,
                   apply_chat_template=True, log_samples=True, bootstrap_iters=1000, task_manager=task_manager)
    current, reference = [simple_evaluate(model=runner, **options) for runner in (native, baseline)]
    paired = paired_accuracy(current["samples"], reference["samples"])
    sample_fingerprints = {}
    for task, records in current["samples"].items():
        docs = [(row["doc_id"], row["doc_hash"], row.get("filter"), row.get("target_hash"),
                 _scoring_arguments(row)) for row in records]
        sample_fingerprints[task] = {"rows": len(docs), "sha256": raw_hash(docs)}
    return dict(lm_eval=version("lm_eval"), tasks=args.tasks, limit=args.limit, num_fewshot=args.num_fewshot,
                context=capacity, native_truncated_requests=native.truncated,
                minimind_truncated_requests=baseline.truncated,
                continuation_boundary_policy="preserve-full-prompt-v2", batch_size=args.batch_size,
                native_boundary_fallbacks=native.boundary_fallbacks,
                minimind_boundary_fallbacks=baseline.boundary_fallbacks,
                default_generation_output_tokens=args.output_tokens,
                native_generation_truncated_prompts=native.generation_truncated_prompts,
                native_generation_text_stops=native.generation_text_stops,
                native_generation_finishes=native.generation_finishes, sample_fingerprints=sample_fingerprints,
                nanochat=_portable_metrics(current["results"]), minimind=_portable_metrics(reference["results"]),
                paired_accuracy=paired)


def _portable_metrics(value):
    """Keep lm-eval's NumPy aggregate scalars numeric in the strict JSON receipt."""
    if isinstance(value, dict):
        return {key: _portable_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable_metrics(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def _scoring_arguments(row):
    # Request argument zero is the model-specific rendered prompt.
    return [args[1:] for args in row.get("arguments", ())]


def paired_accuracy(current, reference):
    if current.keys() != reference.keys():
        raise ValueError("Benchmark tasks differ between models")
    paired = {}
    for task, records in current.items():
        other = reference[task]
        if len(records) != len(other):
            raise ValueError(f"Benchmark inputs differ for {task}")
        seen = set()
        by_filter = {}
        for left, right in zip(records, other, strict=True):
            identity = left["doc_id"], left.get("filter")
            if identity in seen:
                raise ValueError(f"Duplicate benchmark sample for {task}: {identity!r}")
            seen.add(identity)
            # Prompts are rendered by the models' own templates. Targets and
            # request arguments following the prompt must still match.
            if (identity != (right["doc_id"], right.get("filter"))
                    or left["doc_hash"] != right["doc_hash"]
                    or left.get("target_hash") != right.get("target_hash")
                    or _scoring_arguments(left) != _scoring_arguments(right)):
                raise ValueError(f"Benchmark inputs differ for {task}: {identity!r}")
            by_filter.setdefault(identity[1], []).append((left, right))
        metrics = {}
        for filter_name, pairs in by_filter.items():
            for name in ("acc", "acc_norm", "exact_match"):
                if not any(name in left or name in right for left, right in pairs):
                    continue
                scores = [(left.get(name), right.get(name)) for left, right in pairs]
                if any(left not in (0, 1) or right not in (0, 1) for left, right in scores):
                    raise ValueError(f"Incomplete or nonbinary paired {name} for {task}: {filter_name!r}")
                local_only = sum(1 for left, right in scores if left > right)
                reference_only = sum(1 for left, right in scores if right > left)
                key = name if len(by_filter) == 1 else f"{name},{filter_name}"
                metrics[key] = dict(n=len(scores), nanochat_only=local_only, minimind_only=reference_only,
                                    difference=(local_only - reference_only) / len(scores))
        if metrics:
            paired[task] = metrics
    return paired


@torch.inference_mode()
def _official_greedy(model, tokenizer, prompt, max_new_tokens):
    eos = model.generation_config.eos_token_id
    if eos is None or isinstance(eos, (list, tuple)) and not eos:
        eos = tokenizer.eos_token_id
    stop_tokens = tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)
    if not stop_tokens or any(type(token) is not int or token < 0 for token in stop_tokens):
        raise ValueError("MiniMind baseline requires valid EOS token IDs")
    pad = tokenizer.pad_token_id
    generated = model.generate(
        input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=max_new_tokens,
        do_sample=False, eos_token_id=eos, pad_token_id=min(stop_tokens) if pad is None else pad,
        return_dict_in_generate=False,
    )
    tail = generated[0, prompt.shape[-1]:].tolist()
    return tail, "eos" if tail and tail[-1] in stop_tokens else "length"


@torch.inference_mode()
def dialogue(args, model, tokenizer, official, official_tok, device, capacity):
    from nanochat.engine import Engine
    from eval.fixed_scoring import collect_generation

    engine = Engine(model, tokenizer)
    rows, seen, finishes = [], set(), Counter()
    digest = hashlib.sha256()
    with args.dialogue.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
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
            tail, stop = _official_greedy(official, official_tok, official_prompt, args.output_tokens)
            for name, reason in (("nanochat", native_result["finish_reason"]), ("minimind", stop)):
                finishes[f"{name}/{reason}"] += 1
            rows.append(dict(id=example_id, messages=messages,
                             criteria=row.get("criteria"), nanochat=native_result,
                             minimind={"completion": official_tok.decode(tail, skip_special_tokens=True),
                                       "generated_tokens": len(tail), "finish_reason": stop}))
    if not rows:
        raise ValueError("No dialogue cases")
    return dict(context=capacity, output_tokens=args.output_tokens, dialogue_sha256=digest.hexdigest(),
                tools_enabled=False, finishes=finishes, cases=rows)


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
    if args.output.exists() or min(args.context, args.output_tokens, args.batch_size) < 1:
        parser.error("Use a new output path and positive context, output and batch sizes")
    evaluation_code_sha256 = sha256_file(Path(__file__))
    if not args.dialogue and find_spec("lm_eval") is None:
        parser.error("Benchmark evaluation needs lm-eval. Add --extra eval to your uv sync command.")
    device = torch.device(args.device)
    try:
        official, official_tok, baseline = load_baseline(args.baseline, args.baseline_dir,
                                                        args.baseline_weights, device)
    except ValueError as error:
        parser.error(str(error))
    precision = resolve_precision_policy(device, "float32", strict_fp32=True)
    model, tokenizer, metadata = build_model(args.checkpoint, args.step, device, "eval", attention_backend="sdpa",
                                             precision_policy=precision)
    capacity = min(args.context, model.config.sequence_len, official.config.max_position_embeddings)
    report = (dialogue(args, model, tokenizer, official, official_tok, device, capacity) if args.dialogue
              else benchmark(args, model, tokenizer, metadata, official, official_tok, device, capacity))
    with report_file(args.output) as save:
        save(dict(nanochat_checkpoint=metadata["checkpoint_id"], nanochat_step=args.step,
                  nanochat_tokenizer_sha256=metadata["tokenizer"]["sha256"],
                  evaluation_protocol=EVALUATION_PROTOCOL, evaluation_mode="dialogue" if args.dialogue else "benchmark",
                  evaluation_precision="float32", evaluation_device=str(device),
                  evaluation_code_sha256=evaluation_code_sha256, **baseline, **report))


if __name__ == "__main__":
    main()
