"""
Unified evaluation script for base models.

Supports three evaluation modes (comma-separated):
  --eval core    : CORE metric (accuracy on ICL tasks)
  --eval bpb     : Bits per byte on train/val splits, or an explicit --split
  --eval sample  : Generate samples from the model

Default is all three: --eval core,bpb,sample

Examples:

    # Evaluate a nanochat model (e.g. d24) using 8 GPUs
    torchrun --nproc_per_node=8 -m eval.base_eval --model-tag d24 --device-batch-size=16

    # Quick/approximate evaluation using a single GPU
    python -m eval.base_eval --model-tag d24 --device-batch-size=16 --max-per-task=100 --split-tokens=524288
"""
import os
import hashlib
import csv
import time
import json
import yaml
import random
import zipfile
import tempfile
import argparse
import math
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from uuid import uuid4
import torch.distributed as dist
from filelock import FileLock

from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type, download_file_with_lock
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import build_model, load_model
from nanochat.gpt import GPT
from eval.core_eval import evaluate_task
from nanochat.dataloader import (tokenizing_distributed_data_loader_bos_bestfit,
                                 tokenizing_distributed_data_loader_with_state_bos_bestfit,
                                 verified_parquet_sha256)
from nanochat.dataset import (
    DATASET_SPLITS, _dataset_directories, add_dataset_path_argument, fingerprint_base_validation,
    fingerprint_parquet_files, get_parquet_paths,
)
from eval.loss_eval import evaluate_bpb
from eval.eval_buckets import (DEFAULT_LENGTH_EDGES_BYTES, evaluate_grouped_bpb,
                                   validate_length_edges)
from nanochat.engine import Engine
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.generation_config import GenerationConfig
from nanochat.training_generation import preview_kwargs
from nanochat.disk_preflight import check_free_space
from nanochat.training_routes.admission import parse_training_row

# -----------------------------------------------------------------------------
# CORE evaluation

EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"


def place_eval_bundle(file_path):
    """Unzip eval_bundle.zip and place it in the base directory."""
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    with tempfile.TemporaryDirectory(dir=base_dir) as tmpdir:
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            entries = zip_ref.infolist()
            if any(
                not PurePosixPath(entry.filename).parts
                or PurePosixPath(entry.filename).is_absolute()
                or PurePosixPath(entry.filename).parts[0] != "eval_bundle"
                or ".." in PurePosixPath(entry.filename).parts
                for entry in entries
            ):
                raise ValueError(f"Invalid path in evaluation bundle {file_path}")
            uncompressed = sum(entry.file_size for entry in entries if not entry.is_dir())
            check_free_space(eval_bundle_dir, int(uncompressed * 1.2), label="evaluation bundle extraction")
            zip_ref.extractall(tmpdir)
        extracted_bundle_dir = os.path.join(tmpdir, "eval_bundle")
        required = ("core.yaml", "eval_meta_data.csv", "eval_data")
        missing = [name for name in required if not os.path.exists(os.path.join(extracted_bundle_dir, name))]
        if missing:
            raise FileNotFoundError(f"Evaluation bundle archive is missing {missing}")
        os.replace(extracted_bundle_dir, eval_bundle_dir)
    print0(f"Placed eval_bundle directory at {eval_bundle_dir}")


def ensure_core_bundle():
    """Find or extract the local CORE bundle before allocating the model."""
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    with FileLock(eval_bundle_dir + ".lock"):
        if not os.path.exists(eval_bundle_dir):
            archive = download_file_with_lock(EVAL_BUNDLE_URL, "eval_bundle.zip")
            place_eval_bundle(archive)
        required = ("core.yaml", "eval_meta_data.csv", "eval_data")
        missing = [os.path.join(eval_bundle_dir, name) for name in required
                   if not os.path.exists(os.path.join(eval_bundle_dir, name))]
        if missing:
            raise FileNotFoundError(f"Evaluation bundle is incomplete: {missing}")
    return eval_bundle_dir


def evaluate_core(model, tokenizer, device, max_per_task=-1, *, project_scored=False):
    """
    Evaluate a base model on the CORE benchmark.
    Returns dict with results, centered_results, and core_metric.
    """
    eval_bundle_dir = ensure_core_bundle()

    config_path = os.path.join(eval_bundle_dir, "core.yaml")
    data_base_path = os.path.join(eval_bundle_dir, "eval_data")
    eval_meta_data = os.path.join(eval_bundle_dir, "eval_meta_data.csv")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    tasks = config.get('icl_tasks') if isinstance(config, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("CORE bundle has no evaluation tasks")
    missing_tasks = [os.path.join(data_base_path, task["dataset_uri"]) for task in tasks
                     if not os.path.isfile(os.path.join(data_base_path, task["dataset_uri"]))]
    if missing_tasks:
        raise FileNotFoundError(f"Evaluation bundle is missing task data: {missing_tasks}")

    # Load random baseline values
    random_baselines = {}
    with open(eval_meta_data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row['Eval Task']
            if task_name in random_baselines:
                raise ValueError(f"CORE task {task_name!r} has duplicate random baselines")
            random_baseline = row['Random baseline']
            value = float(random_baseline)
            if not math.isfinite(value) or not 0 <= value < 100:
                raise ValueError(f"CORE task {task_name!r} has an invalid random baseline")
            random_baselines[task_name] = value

    # Evaluate each task
    results = {}
    centered_results = {}
    for task in tasks:
        start_time = time.time()
        label = task['label']
        if label in results:
            raise ValueError(f"CORE bundle repeats task label {label!r}")
        if label not in random_baselines:
            raise ValueError(f"CORE task {label!r} has no random baseline")
        task_meta = {
            'task_type': task['icl_task_type'],
            'dataset_uri': task['dataset_uri'],
            'num_fewshot': 0,  # No independent demonstration split in the CORE bundle.
            'continuation_delimiter': task.get('continuation_delimiter', ' ')
        }
        print0(f"Evaluating: {label} ({task_meta['num_fewshot']}-shot, type: {task_meta['task_type']})... ", end='')

        data_path = os.path.join(data_base_path, task_meta['dataset_uri'])
        local_error = None
        data = None
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                data = [parse_training_row(line) for line in f if line.strip()]
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        if dist.is_initialized() and dist.get_world_size() > 1:
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, local_error)
        else:
            errors = [local_error]
        if any(errors):
            raise ValueError(f"CORE task {label!r} could not be loaded on all ranks: {errors}")
        if not data:
            raise ValueError(f"CORE task {label!r} has no examples")

        # Shuffle for consistent subsampling when using max_per_task
        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(data)
        accuracy = evaluate_task(
            model, tokenizer, data, device, task_meta,
            max_examples=max_per_task if max_per_task > 0 else None,
            project_scored=project_scored,
        )
        if not math.isfinite(accuracy):
            raise ValueError(f"CORE task {label!r} produced a nonfinite accuracy")
        results[label] = accuracy
        random_baseline = random_baselines[label]
        centered_result = (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)
        if not math.isfinite(centered_result):
            raise ValueError(f"CORE task {label!r} produced a nonfinite centered result")
        centered_results[label] = centered_result
        elapsed = time.time() - start_time
        print0(f"accuracy: {accuracy:.4f} | centered: {centered_result:.4f} | time: {elapsed:.2f}s")

    core_metric = sum(centered_results.values()) / len(centered_results)
    out = {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric
    }
    return out

@contextmanager
def _bpb_loss_chunks(model, size):
    """Bound the native LM head projection without splitting the attention context."""
    if not size:
        yield
        return
    # GPT normally inherits this setting from its class. Restore that distinction
    # as well as any explicit per-model override, even when scoring fails.
    had_override = 'loss_chunk_size' in vars(model)
    previous = model.loss_chunk_size
    model.loss_chunk_size = size
    try:
        yield
    finally:
        if had_override:
            model.loss_chunk_size = previous
        else:
            del model.loss_chunk_size


def _preview(engine, tokenizer, prompt, settings):
    tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
    options = preview_kwargs(settings, engine.context_policy, len(tokens))
    if options is None:
        print0(f"Skipping preview: prompt fills the sample context ({len(tokens)} tokens)")
        return []
    sequences, _ = engine.generate_batch(tokens, **options)
    return [tokenizer.decode(sample) for sample in sequences]


def _report_slug(args, meta, step_slug):
    directory = args.checkpoint_dir or meta.get("checkpoint_dir")
    checkpoint_id = meta.get("checkpoint_id", "")
    if directory:
        origin = Path(directory).resolve()
    elif args.source or args.model_tag or checkpoint_id:
        origin = f"{args.source or 'base'}/{args.model_tag or ''}"
    else:
        # Legacy loaders without a checkpoint identity use the step-only name.
        return step_slug
    identity = f"{origin}\n{checkpoint_id}"
    return step_slug + "_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# Main

def main():
    parser = argparse.ArgumentParser(description="Base model evaluation")
    add_dataset_path_argument(parser)
    add_attention_backend_argument(parser)
    parser.add_argument('--eval', type=str, default='core,bpb,sample', help='Comma-separated evaluations to run: core,bpb,sample (default: all)')
    parser.add_argument('--split', choices=DATASET_SPLITS, help='Evaluate only this BPB split (default: train and val)')
    parser.add_argument('--model-tag', type=str, default=None, help='nanochat model tag to identify the checkpoint directory')
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument('--source', choices=('base', 'cpt'))
    origin.add_argument('--checkpoint-dir', type=Path, help='Explicit checkpoint directory')
    parser.add_argument('--step', type=int, default=None, help='Model step to load (default = last)')
    parser.add_argument('--max-per-task', type=int, default=-1, help='Max examples per CORE task (-1 = all)')
    parser.add_argument('--core-project-scored', action='store_true',
                        help='Experimental CORE scoring with the native LM head only at continuation positions')
    parser.add_argument('--device-batch-size', type=int, default=32, help='Per-device batch size for BPB evaluation')
    parser.add_argument('--bpb-loss-chunk-size', type=int, default=0,
                        help='Maximum token positions per native GPT output projection for BPB, '
                             'including breakdowns (0 keeps the model default)')
    parser.add_argument('--split-tokens', type=int, default=40*524288, help='Number of tokens to evaluate per split for BPB')
    parser.add_argument('--bpb-breakdown', action='store_true',
                        help='Report BPB by original text byte length, language, and domain')
    parser.add_argument('--bpb-length-edges-bytes', type=str,
                        default=','.join(str(edge) for edge in DEFAULT_LENGTH_EDGES_BYTES),
                        help='Increasing original UTF-8 byte boundaries for BPB length buckets')
    parser.add_argument('--bpb-language-map', type=str, default=None,
                        help='Optional JSON source_id-to-language map for rows without a language column')
    parser.add_argument('--packing-buffer-size', type=int, default=1000, help='Best-Fit buffer size for the BPB protocol')
    parser.add_argument('--bad-sample-policy', choices=('error', 'skip'), default=None,
                        help='invalid row policy for BPB (default: saved training policy)')
    parser.add_argument('--max-document-chars', type=int, default=None,
                        help='optional pre-tokenization character limit for BPB')
    parser.add_argument('--max-document-tokens', type=int, default=None,
                        help='optional encoded document length limit for BPB')
    parser.add_argument('--allow-different-val-data', action='store_true',
                        help='allow validation on data other than the checkpoint-bound validation split')
    parser.add_argument('--independent-documents', action=argparse.BooleanOptionalAction, default=None,
                        help='BPB document boundary policy (default: saved training policy)')
    parser.add_argument('--reset-document-positions', action=argparse.BooleanOptionalAction, default=None,
                        help='experimental BPB RoPE position policy (default: saved training policy)')
    parser.add_argument('--device-type', type=str, default='', help='cuda|cpu|mps (empty = autodetect)')
    args = parser.parse_args()
    if args.checkpoint_dir is not None and (args.step is None or args.step < 0 or args.model_tag is not None):
        parser.error('--checkpoint-dir requires a nonnegative --step and excludes --model-tag')

    # Parse evaluation modes
    eval_modes = set(mode.strip() for mode in args.eval.split(','))
    valid_modes = {'core', 'bpb', 'sample'}
    invalid = eval_modes - valid_modes
    if invalid:
        parser.error(f"Invalid eval modes: {invalid}. Valid: {valid_modes}")
    if args.core_project_scored and 'core' not in eval_modes:
        parser.error('--core-project-scored requires CORE evaluation')
    if args.split and 'bpb' not in eval_modes:
        parser.error('--split requires BPB evaluation')
    if args.bpb_loss_chunk_size < 0:
        parser.error('--bpb-loss-chunk-size must be nonnegative')
    if args.bpb_loss_chunk_size and 'bpb' not in eval_modes:
        parser.error('--bpb-loss-chunk-size requires BPB evaluation')
    if args.bpb_breakdown and 'bpb' not in eval_modes:
        parser.error('--bpb-breakdown requires BPB evaluation')
    if args.bpb_language_map and not args.bpb_breakdown:
        parser.error('--bpb-language-map requires --bpb-breakdown')
    try:
        length_edges = validate_length_edges(
            int(part.strip()) for part in args.bpb_length_edges_bytes.split(',')
        )
    except ValueError as error:
        parser.error(f'--bpb-length-edges-bytes: {error}')
    if args.packing_buffer_size <= 0 or args.device_batch_size <= 0:
        parser.error('--packing-buffer-size and --device-batch-size must be positive')

    if 'core' in eval_modes:
        ensure_core_bundle()

    # Distributed / precision setup
    device_type = autodetect_device_type() if args.device_type == '' else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # Load model and tokenizer
    options = dict(attention_backend=args.attention_backend)
    if args.checkpoint_dir is not None:
        model, tokenizer, meta = build_model(args.checkpoint_dir, args.step, device, "eval", **options)
    else:
        model, tokenizer, meta = load_model(
            args.source or "base", device, phase="eval", model_tag=args.model_tag, step=args.step, **options,
        )
    if args.bpb_loss_chunk_size and not isinstance(model, GPT):
        parser.error('--bpb-loss-chunk-size requires a native nanochat GPT checkpoint')
    sequence_len = meta["model_config"]["sequence_len"]
    if args.independent_documents is None:
        args.independent_documents = bool(meta.get("training_policy", {}).get(
            "independent_documents", meta.get("user_config", {}).get("independent_documents", False)
        ))
    if args.reset_document_positions is None:
        args.reset_document_positions = bool(meta.get("training_policy", {}).get(
            "reset_document_positions", meta.get("user_config", {}).get("reset_document_positions", False)
        ))
    if args.reset_document_positions and not args.independent_documents:
        parser.error('--reset-document-positions requires --independent-documents')
    saved_data_policy = meta.get('user_config', {})
    if args.bad_sample_policy is None:
        args.bad_sample_policy = saved_data_policy.get('bad_sample_policy') or 'error'
    for option in ('max_document_chars', 'max_document_tokens'):
        if getattr(args, option) is None:
            setattr(args, option, saved_data_policy.get(option))
        value = getattr(args, option)
        if value is not None and value <= 0:
            parser.error(f'--{option.replace("_", "-")} must be positive')
    model_name = f"base_model (step {meta['step']})"
    step_slug = f"base_model_{meta['step']:06d}"
    model_slug = _report_slug(args, meta, step_slug)

    print0(f"Evaluating model: {model_name}")
    print0(f"Eval modes: {', '.join(sorted(eval_modes))}")

    # Results to log
    core_results = None
    bpb_results = {}
    samples = []
    unconditioned_samples = []

    # --- Sampling ---
    if 'sample' in eval_modes:
        print0("\n" + "="*80)
        print0("Model Samples")
        print0("="*80)
        if ddp_rank == 0:
            prompts = [
                "The capital of France is",
                "The chemical symbol of gold is",
                "If yesterday was Friday, then tomorrow will be",
                "The opposite of hot is",
                "The planets of the solar system are:",
                "My favorite color is",
                "If 5*x + 3 = 13, then x is",
            ]
            engine = Engine(model, tokenizer)
            print0("\nConditioned samples:")
            conditioned = GenerationConfig(0.0, None, 16, enable_tools=True)
            for prompt in prompts:
                for sample_str in _preview(engine, tokenizer, prompt, conditioned):
                    print0("-" * 80)
                    print0(sample_str)
                    samples.append(sample_str)

            print0("\nUnconditioned samples:")
            unconditioned = GenerationConfig(1.0, None, 128, enable_tools=True, num_samples=8)
            for sample_str in _preview(engine, tokenizer, "", unconditioned):
                print0("-" * 80)
                print0(sample_str)
                unconditioned_samples.append(sample_str)

    # --- BPB evaluation ---
    if 'bpb' in eval_modes:
        language_map = {}
        language_map_sha256 = None
        if args.bpb_breakdown and args.bpb_language_map:
            map_status = [None]
            if ddp_rank == 0:
                try:
                    map_bytes = Path(args.bpb_language_map).read_bytes()
                    language_map_sha256 = hashlib.sha256(map_bytes).hexdigest()
                    language_map = json.loads(map_bytes)
                    if (not isinstance(language_map, dict)
                            or any(not isinstance(key, str) or not isinstance(value, str)
                                   or not value for key, value in language_map.items())):
                        raise ValueError('language map must be a JSON object of source IDs to nonempty labels')
                    map_status[0] = (language_map, language_map_sha256, None)
                except Exception as error:
                    map_status[0] = (None, None, f'{type(error).__name__}: {error}')
            if ddp_world_size > 1:
                dist.broadcast_object_list(map_status, src=0)
            language_map, language_map_sha256, map_error = map_status[0]
            if map_error:
                raise ValueError(f'Cannot load BPB language map: {map_error}')
        data_directories = list(_dataset_directories(args.dataset_path))
        from data.parquet.quality import verify_manifest
        for directory in data_directories:
            if (directory / "manifest.json").is_file():
                verify_manifest(directory, shard_sha256=verified_parquet_sha256)
        token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
        print0("\n" + "="*80)
        print0("BPB Evaluation")
        print0("="*80)
        tokens_per_step = args.device_batch_size * sequence_len * ddp_world_size
        if args.split_tokens % tokens_per_step != 0:
            # Adjust to nearest multiple
            args.split_tokens = (args.split_tokens // tokens_per_step) * tokens_per_step
            print0(f"Adjusted split_tokens to {args.split_tokens} (must be divisible by {tokens_per_step})")
        steps = args.split_tokens // tokens_per_step
        if steps <= 0:
            parser.error(f"--split-tokens must be at least {tokens_per_step} for the current batch and world size.")
        print0(f"BPB document policy: {'independent' if args.independent_documents else 'legacy causal'}")
        print0(f"BPB RoPE position policy: {'reset per document' if args.reset_document_positions else 'continuous'}")
        print0(f"BPB packing buffer: {args.packing_buffer_size}")
        if args.bpb_loss_chunk_size:
            print0(f"BPB loss chunk size: {args.bpb_loss_chunk_size} token positions")

        splits = (args.split,) if args.split else ("train", "val")
        for split_name in splits:
            current_fingerprint = None
            if split_name == "val" and not args.allow_different_val_data:
                saved_fingerprint = meta.get("validation_data_fingerprint")
                if saved_fingerprint is not None:
                    fingerprint_status = [None]
                    if ddp_rank == 0:
                        try:
                            fingerprint_status[0] = (
                                fingerprint_base_validation(args.dataset_path, checkpoint_metadata=meta), None,
                            )
                        except Exception as error:
                            fingerprint_status[0] = (None, f"{type(error).__name__}: {error}")
                    if ddp_world_size > 1:
                        dist.broadcast_object_list(fingerprint_status, src=0)
                    current_fingerprint, fingerprint_error = fingerprint_status[0]
                    if fingerprint_error:
                        raise ValueError(f"Cannot verify validation data: {fingerprint_error} "
                                         "Use --allow-different-val-data for a separate evaluation.")
            loader_function = (tokenizing_distributed_data_loader_with_state_bos_bestfit
                               if args.bpb_breakdown else tokenizing_distributed_data_loader_bos_bestfit)
            loader = loader_function(
                tokenizer, args.device_batch_size, sequence_len, split_name, device=device,
                data_dir=args.dataset_path, independent_documents=args.independent_documents,
                buffer_size=args.packing_buffer_size,
                bad_sample_policy=args.bad_sample_policy,
                max_document_chars=args.max_document_chars,
                max_document_tokens=args.max_document_tokens,
                finite=True,
                **({'track_packed_refs': True, 'allow_empty_eval_rank': True}
                   if args.bpb_breakdown else {'report_eval_stats': True}),
            )
            if args.bpb_breakdown:
                with _bpb_loss_chunks(model, args.bpb_loss_chunk_size):
                    breakdown = evaluate_grouped_bpb(
                        model, loader, steps, token_bytes,
                        reset_document_positions=args.reset_document_positions,
                        language_map=language_map, length_edges=length_edges,
                    )
                bpb = breakdown['overall']['bpb']
                unique_documents = breakdown['overall']['documents_started']
                scored_bytes = breakdown['overall']['scored_bytes']
                artifact_status = [None]
                if ddp_rank == 0:
                    try:
                        data_fingerprint = current_fingerprint or fingerprint_parquet_files(
                            get_parquet_paths(split_name, args.dataset_path)
                        )
                        output_dir = Path(get_base_dir()) / 'base_eval'
                        output_dir.mkdir(parents=True, exist_ok=True)
                        evaluation_id = uuid4().hex
                        # BPB already uses a unique evaluation ID. Preserve its public filename prefix.
                        bpb_slug = model_slug if args.checkpoint_dir is not None else step_slug
                        output_path = output_dir / f'{bpb_slug}_{split_name}_bpb_{evaluation_id}.json'
                        staged_path = output_path.with_suffix('.json.tmp')
                        artifact = {
                            **breakdown,
                            'checkpoint': {
                                'directory': meta.get('checkpoint_dir'),
                                'step': meta['step'],
                                'checkpoint_id': meta.get('checkpoint_id'),
                                'run_identity': meta.get('run_identity'),
                                'file_integrity': meta.get('checkpoint_file_integrity'),
                            },
                            'evaluation': {
                                'evaluation_id': evaluation_id,
                                'split': split_name,
                                'data_fingerprint_sha256': data_fingerprint,
                                'tokenizer_sha256': (meta.get('tokenizer') or {}).get('sha256'),
                                'language_map_sha256': language_map_sha256,
                                'device_batch_size': args.device_batch_size,
                                'bpb_loss_chunk_size': args.bpb_loss_chunk_size,
                                'sequence_len': sequence_len,
                                'steps': steps,
                                'observed_batch_steps': breakdown['max_batches'],
                                'sampling': 'single_pass',
                                'independent_documents': args.independent_documents,
                                'reset_document_positions': args.reset_document_positions,
                                'packing_buffer_size': args.packing_buffer_size,
                                'max_document_chars': args.max_document_chars,
                                'max_document_tokens': args.max_document_tokens,
                            },
                        }
                        with staged_path.open('w', encoding='utf-8') as stream:
                            json.dump(artifact, stream, ensure_ascii=False, indent=2, allow_nan=False)
                            stream.write('\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(staged_path, output_path)
                        artifact_status[0] = (str(output_path), None)
                    except Exception as error:
                        artifact_status[0] = (None, f'{type(error).__name__}: {error}')
                if ddp_world_size > 1:
                    dist.broadcast_object_list(artifact_status, src=0)
                output_path, artifact_error = artifact_status[0]
                if artifact_error:
                    raise RuntimeError(f'Cannot publish BPB breakdown: {artifact_error}')
                print0(f'{split_name} BPB breakdown: {output_path}')
            else:
                with _bpb_loss_chunks(model, args.bpb_loss_chunk_size):
                    details = evaluate_bpb(model, loader, steps, token_bytes,
                                           reset_document_positions=args.reset_document_positions,
                                           return_details=True)
                bpb = details['bpb']
                unique_documents = details['unique_documents']
                scored_bytes = details['scored_bytes']
            bpb_results[split_name] = bpb
            print0(f"{split_name} bpb: {bpb:.6f} | unique documents: {unique_documents} | scored bytes: {scored_bytes}")

    # --- CORE evaluation ---
    if 'core' in eval_modes:
        print0("\n" + "="*80)
        print0("CORE Evaluation")
        print0("="*80)
        if args.core_project_scored:
            print0("CORE projection: scored positions only (experimental)")
        core_results = evaluate_core(model, tokenizer, device, max_per_task=args.max_per_task,
                                     project_scored=args.core_project_scored)

        # Write CSV output
        if ddp_rank == 0:
            base_dir = get_base_dir()
            suffix = "_core_project_scored" if args.core_project_scored else ""
            output_csv_path = os.path.join(base_dir, "base_eval", f"{model_slug}{suffix}.csv")
            os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
            # Keep the stable filename without truncating a linked checkpoint or
            # publishing a partially formatted report.
            with tempfile.TemporaryDirectory(dir=os.path.dirname(output_csv_path)) as staging:
                staged_csv = Path(staging) / "core.csv"
                with staged_csv.open('w', encoding='utf-8', newline='') as f:
                    f.write(f"{'Task':<35}, {'Accuracy':<10}, {'Centered':<10}\n")
                    for label in core_results["results"]:
                        acc = core_results["results"][label]
                        centered = core_results["centered_results"][label]
                        f.write(f"{label:<35}, {acc:<10.6f}, {centered:<10.6f}\n")
                    f.write(f"{'CORE':<35}, {'':<10}, {core_results['core_metric']:<10.6f}\n")
                os.replace(staged_csv, output_csv_path)
            print0(f"\nResults written to: {output_csv_path}")
            print0(f"CORE metric: {core_results['core_metric']:.4f}")

    compute_cleanup()


if __name__ == "__main__":
    main()
