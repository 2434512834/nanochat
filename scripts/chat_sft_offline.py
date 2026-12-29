"""Early offline dependency checks for the SFT training entry point."""

from pathlib import Path

import torch.distributed as dist

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
from nanochat.checkpoint_selection import resolve_checkpoint
from nanochat.offline import offline_enabled, preflight_offline
from nanochat.chat_protocol import require_training_chat_binding


def sft_offline_issues(*, base_dir, source, model_tag, step, load_optimizer,
                       world_size, dataset_path, need_test_split, mmlu_epochs,
                       gsm8k_epochs, chatcore_enabled, attention_backend,
                       inspect_shared=True, verifiable_task_dir=None, reasoning_corpus=None,
                       verify_rl_holdout=False, sampling_recipe=None, fresh_sft=False,
                       expert_parallel=False, recipe_snapshot=None, purpose=None, checkpoint_id=None):
    """Collect local resources the chosen SFT run will actually read."""
    if not offline_enabled():
        return []
    base = Path(base_dir).expanduser()
    issues = []
    model_paths = []
    tokenizer_dir = None
    dataset_paths = []
    dataset_splits = ("train", "val", "test") if need_test_split else ("train", "val")
    task_caches = set()

    if inspect_shared:
        checkpoint_root = base / CHECKPOINT_FAMILIES[source]
        if model_tag is not None and step is not None:
            explicit_dir = checkpoint_root / model_tag
            model_paths.extend((explicit_dir / f"meta_{step:06d}.json", explicit_dir / f"model_{step:06d}.pt"))
        try:
            selection_purpose = purpose or ("resume" if source == "sft" and not fresh_sft else "initialize")
            selected = resolve_checkpoint(
                checkpoint_root, source=source, purpose=selection_purpose, model_tag=model_tag, step=step,
                checkpoint_id=checkpoint_id,
                optimizer_world_size=world_size if load_optimizer and source == "base" else None,
            )
        except (OSError, ValueError) as error:
            issues.append(f"source checkpoint: {error}")
        else:
            metadata = selected.metadata
            if selection_purpose == "resume":
                config = metadata["sft_resume"]["config"]
                dataset_path = dataset_path or config.get("sft_dataset_path")
                verifiable_task_dir = verifiable_task_dir or config.get("verifiable_task_dir")
                reasoning_corpus = reasoning_corpus or config.get("reasoning_corpus")
                sampling_recipe = sampling_recipe or config.get("sft_sampling_recipe")
                if "chatcore_every" in config:
                    chatcore_enabled = config["chatcore_every"] > 0
                if (config.get("validation_partition") or {}).get("local_overlap_check"):
                    verify_rl_holdout = True
                ranks = metadata["optimizer_ranks"]
                if len(ranks) != world_size:
                    issues.append(f"SFT resume optimizer rank count {len(ranks)} differs from world size {world_size}")
                try:
                    require_training_chat_binding(metadata, "sft_resume", metadata["tokenizer"]["sha256"])
                except ValueError as error:
                    issues.append(f"SFT resume checkpoint: {error}")

        if reasoning_corpus:
            from data.reasoning_corpus import load_split
            try:
                for split in ("train", "dev"):
                    load_split(reasoning_corpus, split)
            except (OSError, ValueError, KeyError) as error:
                issues.append(f"reasoning training corpus: {error}")
        elif dataset_path:
            dataset_paths.append(dataset_path)
        elif verifiable_task_dir:
            from data.verifiable_tasks import load_sft_splits
            try:
                load_sft_splits(verifiable_task_dir, include_test=need_test_split)
            except (OSError, ValueError, KeyError) as error:
                issues.append(f"verifiable task corpus: {error}")
        elif _local_recipe(sampling_recipe, issues, recipe_snapshot) is False:
            task_caches.update({
                ("HuggingFaceTB/smol-smoltalk", "default", "train"),
                ("HuggingFaceTB/smol-smoltalk", "default", "test"),
                ("cais/mmlu", "all", "validation"),
                ("cais/mmlu", "all", "test"),
                ("openai/gsm8k", "main", "train"),
                ("openai/gsm8k", "main", "test"),
            })
            if mmlu_epochs:
                task_caches.add(("cais/mmlu", "all", "auxiliary_train"))
        if verify_rl_holdout:
            task_caches.add(("openai/gsm8k", "main", "train"))
        if chatcore_enabled:
            task_caches.update({
                ("allenai/ai2_arc", "ARC-Easy", "test"),
                ("allenai/ai2_arc", "ARC-Challenge", "test"),
                ("cais/mmlu", "all", "test"),
                ("openai/gsm8k", "main", "test"),
                ("openai/openai_humaneval", "openai_humaneval", "test"),
            })

    issues.extend(preflight_offline(
        dataset_paths=dataset_paths, dataset_splits=dataset_splits,
        tokenizer_dir=tokenizer_dir, model_paths=model_paths,
        task_caches=sorted(task_caches), attention_backend=attention_backend,
        base_dir=base,
    ))
    return issues


def _local_recipe(path, issues, snapshot=None):
    if not path:
        return False
    from nanochat.local_recipe import FORMAT, read_recipe
    try:
        return read_recipe(path, snapshot=snapshot).get("format") == FORMAT
    except (OSError, ValueError) as error:
        issues.append(f"SFT recipe: {error}")
        return None


def require_sft_offline_resources(*, rank, world_size, ddp, **kwargs):
    """Make an offline preflight failure identical and visible on every rank."""
    local_mode = offline_enabled()
    modes = [None] * world_size
    if ddp:
        dist.all_gather_object(modes, local_mode)
    else:
        modes[0] = local_mode
    if len(set(modes)) != 1:
        raise RuntimeError("NANOCHAT_OFFLINE differs across SFT ranks")
    if not local_mode:
        return
    try:
        local_issues = sft_offline_issues(inspect_shared=rank == 0,
                                          world_size=world_size, **kwargs)
    except Exception as error:
        local_issues = [f"preflight failed: {type(error).__name__}: {error}"]
    gathered = [None] * world_size
    if ddp:
        dist.all_gather_object(gathered, local_issues)
    else:
        gathered[0] = local_issues
    failures = [f"rank {source_rank}: {issue}"
                for source_rank, issues in enumerate(gathered) for issue in issues]
    if failures:
        raise FileNotFoundError("SFT offline preflight found missing or invalid local resources:\n- "
                                + "\n- ".join(failures))
