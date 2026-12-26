"""
Evaluate the Chat model.
All the generic code lives here, and all the evaluation-specific
code lives in nanochat directory and is imported from here.

Example runs:
python -m eval.chat_eval -i sft -a ARC-Easy
torchrun --nproc_per_node=8 -m eval.chat_eval -- -i sft -a ARC-Easy
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path
from uuid import uuid4
import torch
import torch.distributed as dist

from nanochat.assistant_response import parse_generation_metadata
from eval.eval_protocol import renderer_record, context_band, summarize_bands, tool_outcomes
from nanochat.common import compute_init, compute_cleanup, get_dist_info, print0, autodetect_device_type, get_base_dir
from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, build_model, load_model, tokenizer_sha256
from nanochat.engine import Engine
from nanochat.context_policy import render_completion_prompt, resolve_context_policy
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.generation_config import (
    CHAT_EVAL_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)
from nanochat.run_identity import source_fingerprint

from eval.humaneval import HumanEval
from eval.mmlu import MMLU
from eval.arc import ARC
from eval.gsm8k import GSM8K

_PREFLIGHT_CACHE_BYTES = 64 * 1024 * 1024

# -----------------------------------------------------------------------------
# Generative evaluation loop (we go one problem at a time, sample, evaluate)

def _sha256_json(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _aggregate_counts(kind, num_passed, total, local_error, *, ddp, world_size, device):
    """Make every rank reject a failed evaluation before either count reduction."""
    failures = [None] * world_size
    if ddp:
        dist.all_gather_object(failures, local_error)
    else:
        failures[0] = local_error
    if any(failures):
        raise ValueError(f"{kind} evaluation failed: {failures}")

    if not ddp:
        return num_passed, total
    num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
    total_tensor = torch.tensor([total], dtype=torch.long, device=device)
    dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
    return num_passed_tensor.item(), total_tensor.item()


def _gather_item_results(local_items, expected):
    ddp, _, _, world_size = get_dist_info()
    gathered = [None] * world_size
    if ddp:
        dist.all_gather_object(gathered, local_items)
    else:
        gathered[0] = local_items
    items = sorted((item for group in gathered for item in group), key=lambda item: item["index"])
    if [item["index"] for item in items] != list(range(expected)):
        raise ValueError("Chat evaluation item coverage is incomplete or duplicated")
    return items

def _prepared_size(conversation, prompt, remaining):
    """Conservatively estimate the Python memory retained for one prepared item."""
    size = sys.getsizeof(prompt) + len(prompt) * sys.getsizeof(0) + 128
    if size > remaining:
        return size
    pending = [conversation]
    seen = set()
    while pending and size <= remaining:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        size += sys.getsizeof(item)
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            pending.extend(item)
    return size


def _render_eval_prompt(tokenizer, conversation):
    return tokenizer.render_for_completion(conversation, max_tokens=None)


def _preflight_task_context(task_object, tokenizer, model, context_policy, num_problems, generation_budget,
                            *, cache_for_index=None):
    """Check every selected item before scoring and retain bounded local work."""
    failures = []
    longest = 0
    prepared = {}
    cached_bytes = 0
    for index in range(num_problems):
        conversation = task_object[index]
        prompt = _render_eval_prompt(tokenizer, conversation)
        longest = max(longest, len(prompt))
        valid = True
        try:
            if generation_budget:
                context_policy.check_request(len(prompt), generation_budget, model=model)
            else:
                context_policy.check_sequence_len(len(prompt), model=model, purpose="categorical scoring")
        except ValueError as error:
            failures.append((index, str(error)))
            valid = False
        if valid and cache_for_index is not None and cache_for_index(index):
            entry_size = _prepared_size(conversation, prompt, _PREFLIGHT_CACHE_BYTES - cached_bytes)
            if cached_bytes + entry_size <= _PREFLIGHT_CACHE_BYTES:
                prepared[index] = (conversation, prompt)
                cached_bytes += entry_size
    if failures:
        index, reason = failures[0]
        raise ValueError(
            f"Context preflight rejected {len(failures)}/{num_problems} selected examples "
            f"(longest prompt {longest} tokens; first index {index}: {reason}). "
            "No examples were skipped or scored."
        )
    return prepared

def run_generative_eval(task_object, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k,
                        max_problems=None, *, report_items=False, enable_tools=True, seed=42):

    ddp, ddp_rank, _, ddp_world_size = get_dist_info()
    device = model.get_device()

    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)
    if num_problems <= 0:
        raise ValueError("Generative evaluation has no problems in the selected dataset or budget.")
    if num_samples <= 0:
        raise ValueError("Generative evaluation requires at least one sample per problem.")
    if max_new_tokens < 1:
        raise ValueError("Generative evaluation requires a positive generation budget.")
    prepared = _preflight_task_context(
        task_object, tokenizer, model, engine.context_policy, num_problems, max_new_tokens,
        cache_for_index=lambda index: index % ddp_world_size == ddp_rank,
    )

    # Run the evaluation
    num_passed, total = 0, 0
    local_items = []
    pending = []
    local_error = None
    for i in range(ddp_rank, num_problems, ddp_world_size):
        try:
            cached = prepared.pop(i, None)
            if cached is None:
                conversation = task_object[i]
                encoded_prompt = render_completion_prompt(
                    tokenizer, conversation, engine.context_policy,
                    model=model, max_new_tokens=max_new_tokens, label=f"Evaluation example {i}",
                )
            else:
                conversation, encoded_prompt = cached
            generation = engine.generate_batch(
                encoded_prompt, num_samples=num_samples, max_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k, seed=seed, enable_tools=enable_tools,
                return_metadata=True,
            )
            results, _, metadata = generation
            if len(results) != num_samples or len(metadata) != num_samples:
                raise ValueError(
                    f"Expected {num_samples} candidates, got {len(results)} sequences "
                    f"and {len(metadata)} metadata records"
                )
            prefix_length = len(encoded_prompt)
            responses = [parse_generation_metadata(item, tokenizer, enable_tools=enable_tools)
                         for item in metadata]
            for tokens, response in zip(results, responses, strict=True):
                if tuple(tokens[prefix_length:]) != response.history_token_ids:
                    raise ValueError("Generation response metadata differs from its token sequence")
            completions = [response.content for response in responses]
            pending.append((i, conversation, encoded_prompt, completions, responses if report_items else None,
                            metadata if report_items else None))
        except Exception as error:
            local_error = f"example {i}: {type(error).__name__}: {error}"
            break

    if ddp:
        dist.barrier()
    for i, conversation, encoded_prompt, completions, responses, metadata in pending:
        try:
            outcomes = [task_object.evaluate(conversation, completion) for completion in completions]
            passed = any(outcomes)
            if report_items:
                local_items.append({"index": i, "input_sha256": _sha256_json(conversation),
                                    "prompt_token_sha256": _sha256_json(encoded_prompt),
                                    "prompt_tokens": len(encoded_prompt), "completions": completions,
                                    "raw_completions": [r.completion for r in responses],
                                    "truncated": False,
                                    "prompt_messages": conversation["messages"][:-1],
                                    "reference": conversation["messages"][-1]["content"],
                                    "sample_correct": [bool(value) for value in outcomes],
                                    "correct": bool(passed), "generation": metadata,
                                    "responses": [{
                                        "content": response.content,
                                        "reasoning_content": response.reasoning_content,
                                        "tool_calls": [asdict(call) for call in response.tool_calls],
                                        "tool_results": [asdict(event) for event in response.tool_results],
                                    } for response in responses]})
            total += 1
            num_passed += int(passed)
            print(f"\r\033[KRank {ddp_rank} | {num_passed}/{total} ({100*num_passed/total:.2f}%)", end='', flush=True)
        except Exception as error:
            local_error = f"example {i}: {type(error).__name__}: {error}"
            break

    # Finish the in-place progress line with a newline before final summary
    print()

    num_passed, total = _aggregate_counts(
        "Generative", num_passed, total, local_error, ddp=ddp, world_size=ddp_world_size, device=device,
    )

    print0("=" * 50)
    print0(f"Final: {num_passed}/{total} ({100*num_passed/total:.2f}%)")

    # Return the accuracy
    accuracy = num_passed/total
    return (accuracy, _gather_item_results(local_items, num_problems)) if report_items else accuracy

# -----------------------------------------------------------------------------
# Categorical evaluation loop
# A lot easier because we don't have to sample. Therefore, we can actually go
# batches at a time and just check the logits for correct answer choices.

def _tool_summary(items):
    events = [event for item in items for response in item.get("responses", ())
              for event in response["tool_results"]]
    successes = sum(event["status"] == "success" for event in events)
    return {"calls": len(events), "successes": successes, "failures": len(events) - successes}


def run_categorical_eval(task_object, tokenizer, model, batch_size, max_problems=None,
                         context_policy=None, *, report_items=False):

    ddp, ddp_rank, _, ddp_world_size = get_dist_info()
    device = model.get_device()
    bos = tokenizer.get_bos_token_id() # use BOS as pad token is ok, these positions are ignored

    # We'll process batches of independent problems at a time because there is no sampling needed
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)
    if num_problems <= 0:
        raise ValueError("Categorical evaluation has no problems in the selected dataset or budget.")
    if batch_size <= 0:
        raise ValueError("Categorical evaluation batch size must be positive.")
    context_policy = context_policy or getattr(model, "context_policy", None) or resolve_context_policy(model.config)
    prepared = _preflight_task_context(
        task_object, tokenizer, model, context_policy, num_problems, 0,
        cache_for_index=lambda index: (index // batch_size) % ddp_world_size == ddp_rank,
    )
    ceil_div = lambda x, y: -(-x // y)
    num_batches = ceil_div(num_problems, batch_size)

    # Run the evaluation
    letter_to_id_cache = {} # many letters will repeat often, let's save the tokenizer some work
    num_passed, total = 0, 0
    local_items = []
    local_error = None
    try:
        for i in range(ddp_rank, num_batches, ddp_world_size):
            i0, i1 = i * batch_size, min((i + 1) * batch_size, num_problems)
            conversations = []
            raw_prompt_ids = []
            for index in range(i0, i1):
                cached = prepared.pop(index, None)
                if cached is None:
                    conversation = task_object[index]
                    prompt = _render_eval_prompt(tokenizer, conversation)
                else:
                    conversation, prompt = cached
                conversations.append(conversation)
                raw_prompt_ids.append(prompt)
            max_length = max(len(ids) for ids in raw_prompt_ids)
            context_policy.check_sequence_len(max_length, model=model, purpose="categorical scoring")
            answer_time_positions = [len(ids) - 1 for ids in raw_prompt_ids]
            padded_prompt_ids = [ids + [bos] * (max_length - len(ids)) for ids in raw_prompt_ids]
            prompt_ids = torch.tensor(padded_prompt_ids, dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(prompt_ids)
            for idx, conversation in enumerate(conversations):
                letters = conversation['letters']
                letter_ids = []
                for letter in letters:
                    if letter not in letter_to_id_cache:
                        encoded_letter = tokenizer.encode(letter)
                        if len(encoded_letter) != 1:
                            raise ValueError(f"Answer choice {letter!r} must be one token")
                        letter_to_id_cache[letter] = encoded_letter[0]
                    letter_ids.append(letter_to_id_cache[letter])
                answer_pos = answer_time_positions[idx]
                focus_logits = logits[idx, answer_pos, letter_ids]
                if not torch.isfinite(focus_logits).all():
                    raise ValueError(f"Categorical example {i0 + idx} has nonfinite scored logits")
                predicted_letter = letters[focus_logits.argmax(dim=-1).item()]
                outcome = task_object.evaluate(conversation, predicted_letter)
                num_passed += int(outcome)
                total += 1
                if report_items:
                    local_items.append({"index": i0 + idx,
                                        "input_sha256": _sha256_json(conversation),
                                        "prompt_token_sha256": _sha256_json(raw_prompt_ids[idx]),
                                        "prompt_tokens": answer_pos + 1,
                                        "truncated": False,
                                        "prompt_messages": conversation["messages"][:-1],
                                        "completion": predicted_letter,
                                        "answer": conversation["messages"][-1]["content"],
                                        "correct": bool(outcome), "finish_reason": None})
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"

    num_passed, total = _aggregate_counts(
        "Categorical", num_passed, total, local_error, ddp=ddp, world_size=ddp_world_size, device=device,
    )

    average = num_passed/total
    print0(f"Final: {num_passed}/{total} ({100*average:.2f}%)")
    return (average, _gather_item_results(local_items, num_problems)) if report_items else average

# -----------------------------------------------------------------------------

def run_chat_eval(task_name, model, tokenizer, engine,
                   batch_size=1, num_samples=1, max_new_tokens=512, temperature=0.0, top_k=50,
                   max_problems=None, *, report_items=False, enable_tools=True, seed=42):
    # Create the evaluation object
    task_module = {
        'HumanEval': HumanEval,
        'MMLU': partial(MMLU, subset="all", split="test"),
        'ARC-Easy': partial(ARC, subset="ARC-Easy", split="test"),
        'ARC-Challenge': partial(ARC, subset="ARC-Challenge", split="test"),
        'GSM8K': partial(GSM8K, subset="main", split="test"),
    }[task_name]
    task_object = task_module()
    # Run the evaluation
    if task_object.eval_type == 'generative':
        acc = run_generative_eval(task_object, tokenizer, model, engine, num_samples, max_new_tokens,
                                  temperature, top_k, max_problems=max_problems,
                                  report_items=report_items, enable_tools=enable_tools, seed=seed)
    elif task_object.eval_type == 'categorical':
        acc = run_categorical_eval(task_object, tokenizer, model, batch_size,
                                   max_problems=max_problems, context_policy=engine.context_policy,
                                   report_items=report_items)
    else:
        raise ValueError(f"Unsupported task evaluation type: {task_object.eval_type}")
    return acc

# -----------------------------------------------------------------------------
if __name__ == "__main__":

    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    add_attention_backend_argument(parser)
    add_generation_arguments(parser, short_flags=True, multiple_samples=True)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument('-i', '--source', choices=tuple(CHECKPOINT_FAMILIES))
    origin.add_argument('--checkpoint-dir', type=Path, help='Explicit checkpoint directory')
    parser.add_argument('-a', '--task-name', type=str, default=None, help="Task name. Default = all tasks. Use | to split multiple tasks.")
    parser.add_argument('-b', '--batch-size', type=int, default=8, help='Batch size for categorical evaluation')
    parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
    parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
    parser.add_argument('-x', '--max-problems', type=int, default=None, help='Max problems to evaluate')
    parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'], help='Device type for evaluation: cuda|cpu|mps. empty => autodetect')
    parser.add_argument('--output', type=Path,
                        help='Item-level JSON report (default: unique path under cache/chat_eval)')
    args = parser.parse_args()
    if args.checkpoint_dir is not None and (args.step is None or args.step < 0 or args.model_tag is not None):
        parser.error('--checkpoint-dir requires a nonnegative --step and excludes --model-tag')
    try:
        generation = resolve_generation_config(
            args, defaults=CHAT_EVAL_GENERATION_DEFAULTS, allow_multiple_samples=True,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.max_problems is not None and args.max_problems < 1:
        parser.error('--max-problems must be positive')

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, _, device = compute_init(device_type)

    options = dict(attention_backend=args.attention_backend)
    if args.checkpoint_dir is not None:
        checkpoint_dir = args.checkpoint_dir.resolve()
        model, tokenizer, meta = build_model(checkpoint_dir, args.step, device, "eval", **options)
        checkpoint_source = str(checkpoint_dir)
    else:
        model, tokenizer, meta = load_model(
            args.source, device, phase="eval", model_tag=args.model_tag, step=args.step, **options,
        )
        checkpoint_source = args.source
    engine = Engine(model, tokenizer, resolve_context_policy(model.config, meta))

    # Get the tasks to evaluate on
    all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
    baseline_accuracies = {
        'ARC-Easy': 0.25, # multiple choice 1 of 4 => 25%
        'ARC-Challenge': 0.25, # multiple choice 1 of 4 => 25%
        'MMLU': 0.25, # multiple choice 1 of 4 => 25%
        'GSM8K': 0.0, # open-ended => 0%
        'HumanEval': 0.0, # open-ended => 0%
    }
    task_names = all_tasks if args.task_name is None else args.task_name.split('|')
    if not task_names or len(task_names) != len(set(task_names)) or any(
            task not in all_tasks for task in task_names):
        parser.error('task names must be distinct members of ' + ', '.join(all_tasks))

    # Run all the task evaluations sequentially
    results = {}
    task_items = {}
    for task_name in task_names:
        acc, items = run_chat_eval(
            task_name,
            model, tokenizer, engine,
            batch_size=args.batch_size,
            num_samples=generation.num_samples,
            max_new_tokens=generation.max_new_tokens,
            temperature=generation.temperature,
            top_k=generation.top_k,
            max_problems=args.max_problems,
            report_items=True,
            enable_tools=generation.enable_tools, seed=generation.seed,
        )
        results[task_name] = acc
        task_items[task_name] = items
        print0(f"{task_name} accuracy: {100 * acc:.2f}%")

    # calculate the ChatCORE metric if we can (similar to CORE, it's the mean centered accuracy)
    # this way, ChatCORE ranges from 0 (at random baseline) to 1 (peak performance)
    all_tasks_were_evaluated = all(task_name in results for task_name in all_tasks)
    chatcore_metric = None
    if all_tasks_were_evaluated:
        centered_mean = 0
        for task_name, acc in results.items():
            baseline_acc = baseline_accuracies.get(task_name, 0.0)
            centered_acc = (acc - baseline_acc) / (1.0 - baseline_acc)
            centered_mean += centered_acc
        chatcore_metric = centered_mean / len(results)
        print0(f"ChatCORE metric: {chatcore_metric:.4f}")

    if ddp_rank == 0:
        evaluation_id = uuid4().hex
        output_path = args.output or Path(get_base_dir()) / 'chat_eval' / f'{evaluation_id}.json'
        if output_path.exists():
            raise FileExistsError(f'Chat evaluation report already exists: {output_path}')
        checkpoint_records = meta.get('checkpoint_manifest', {}).get('files', [])
        model_hashes = [entry['sha256'] for entry in checkpoint_records
                        if entry.get('path', '').startswith('model_')]
        protocol = {
            'version': 2, 'tasks': task_names, 'tokenizer_sha256': tokenizer_sha256(tokenizer),
            **renderer_record(tokenizer=tokenizer), 'answer_projection': 'assistant_text',
            'truncation': 'error', 'train_context_len': engine.context_policy.train_context_len,
            'validated_context_len': engine.context_policy.validated_context_len,
            'runtime_max_len': engine.context_policy.runtime_max_len,
            'temperature': generation.temperature, 'top_k': generation.top_k, 'seed': generation.seed,
            'num_samples': generation.num_samples, 'max_new_tokens': generation.max_new_tokens,
            'max_problems': args.max_problems, 'batch_size': args.batch_size,
            'tools': generation.tools, 'attention_backend': model.attention_backend,
            'compute_dtype': str(model.cos.dtype),
            'scorer_source_sha256': source_fingerprint(Path(__file__).resolve().parents[1])['sha256'],
        }
        for items in task_items.values():
            for item in items:
                budget = generation.max_new_tokens if "generation" in item else 0
                item["context_band"] = context_band(engine.context_policy, item["prompt_tokens"] + budget)
        report = {
            'evaluation_run_id': evaluation_id,
            'protocol': {**protocol, 'protocol_sha256': _sha256_json(protocol)},
            'generation_config': generation.as_dict(),
            'model': {'source': checkpoint_source, 'step': meta.get('step'),
                      'checkpoint_id': meta.get('checkpoint_id'),
                      'checkpoint_file_sha256': model_hashes[0] if len(model_hashes) == 1 else None,
                      'run_identity': meta.get('run_identity')},
            'environment': {'device': str(device), 'torch': torch.__version__,
                            'attention_backend': model.attention_backend,
                            'compute_dtype': str(model.cos.dtype)},
            'results': results, 'chatcore_metric': chatcore_metric,
            'tasks': {task: {'accuracy': results[task], 'total': len(task_items[task]),
                             'by_context_band': summarize_bands(task_items[task]),
                             'tool_execution': _tool_summary(task_items[task]),
                             'sample_answers_by_tool': tool_outcomes(
                                 (response["tool_results"], correct)
                                 for item in task_items[task]
                                 for response, correct in zip(item.get("responses", ()),
                                                              item.get("sample_correct", ()), strict=True)
                             ) if "generation" in task_items[task][0] else None,
                             'items': task_items[task]} for task in task_names},
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        staged = output_path.with_name(f'.{output_path.name}.{evaluation_id}.tmp')
        try:
            with staged.open('w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staged, output_path)  # Atomic no-overwrite publication.
        finally:
            staged.unlink(missing_ok=True)
        print0(f'Chat evaluation report: {output_path}')

    compute_cleanup()
