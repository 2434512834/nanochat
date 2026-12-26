"""
A number of functions that help with evaluating a base model.
"""
from collections import Counter, defaultdict
import math
import torch
import torch.distributed as dist
import torch.nn.functional as F
from nanochat.reasoning.protocol import REGION_IDS, REGION_NAMES
from nanochat.supervised_loss import count_target_regions, regional_metrics, sum_region_losses


def _require_finite_scored_losses(losses, label):
    """Check only this rank; the caller synchronizes all batch failures."""
    if not bool(torch.isfinite(losses).all().item()):
        raise ValueError(f"{label} has NaN or Inf at a scored target position")


def _synchronize_eval_error(error, context, *, steps=None, active=None, expert_forward=None):
    """Collect local failures before another rank enters a model or reduction."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        statuses = [None] * dist.get_world_size()
        message = None if error is None else f"{type(error).__name__}: {error}"
        status = (steps, message, active, expert_forward)
        dist.all_gather_object(statuses, status)
        if steps is not None and any(item[0] != steps for item in statuses):
            raise ValueError(f"{context}: evaluation ranks disagree on the step budget")
        failures = [f"rank {rank}: {item[1]}" for rank, item in enumerate(statuses) if item[1] is not None]
        if failures:
            raise ValueError(f"{context}: {'; '.join(failures)}")
        if any(item[3] != expert_forward for item in statuses):
            raise ValueError(f"{context}: expert-parallel ranks must enter the same evaluation forwards")
        return active is not None and any(item[2] for item in statuses)
    elif error is not None:
        raise error
    return bool(active)


def _validate_eval_batch_tensors(x, y, document_ids):
    if (not torch.is_tensor(x) or not torch.is_tensor(y)
            or x.ndim != 2 or y.shape != x.shape):
        raise ValueError("Evaluation inputs and targets must be aligned 2D tensors")
    if document_ids is not None and (not torch.is_tensor(document_ids)
                                     or document_ids.shape != x.shape):
        raise ValueError("Evaluation document_ids must align with inputs")

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes, *, reset_document_positions=False,
                 return_details=False, context_bos_id=None):
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) No special tokens (e.g. <|bos|>) are included in the metric - they are masked out.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. special tokens).

    The step budget is an upper bound. Exhausted ranks keep participating in
    collectives until all ranks exhaust their shards or reach the budget.
    """
    setup_error = None
    try:
        if steps <= 0:
            raise ValueError("BPB evaluation requires at least one batch; increase the evaluation token budget.")
        device = model.get_device()
        batch_iter = iter(batches)
    except Exception as error:
        setup_error = error
    _synchronize_eval_error(setup_error, "BPB setup failed", steps=steps)
    # record the losses
    total_nats = torch.tensor(0.0, dtype=torch.float64, device=device)
    total_bytes = torch.tensor(0, dtype=torch.int64, device=device)
    local_batches = 0
    local_documents = 0
    # Prefix lengths count preceding document body tokens, excluding BOS.
    edges = (256, 512, 1024, 2048, 4096, 8192)
    if context_bos_id is not None:
        by_prefix = torch.zeros((len(edges) + 1, 2), dtype=torch.float64, device=device)
    for batch_index in range(steps):
        batch_error = None
        batch = None
        try:
            batch = next(batch_iter, None)
            if batch is not None:
                if len(batch) == 2:
                    x, y = batch
                    document_ids = None
                elif len(batch) == 3:
                    x, y, document_ids = batch
                elif len(batch) == 4:
                    x, y, _, document_ids = batch
                else:
                    raise ValueError("BPB batches must contain inputs, targets, and optional state and document IDs.")
                if return_details:
                    if len(batch) != 4 or not isinstance(batch[2], dict):
                        raise ValueError("BPB details require a loader with report_eval_stats=True.")
                    local_documents += batch[2]["batch_metrics"]["documents_started"]
                _validate_eval_batch_tensors(x, y, document_ids)
                if document_ids is None and reset_document_positions:
                    raise ValueError("RoPE position reset requires document_ids in every BPB batch.")
        except Exception as error:
            batch_error = error
        if not _synchronize_eval_error(batch_error, f"BPB batch {batch_index} input failed",
                                       active=batch is not None):
            break
        batch_error = None
        try:
            if batch is not None:
                local_batches += 1
                if document_ids is None:
                    loss2d = model(x, y, loss_reduction='none')
                elif reset_document_positions:
                    loss2d = model(x, y, loss_reduction='none', document_ids=document_ids,
                                   reset_document_positions=True)
                else:
                    loss2d = model(x, y, loss_reduction='none', document_ids=document_ids)
                loss2d = loss2d.reshape(-1)
                targets = y.reshape(-1)
                valid = targets >= 0
                safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
                byte_lengths = torch.where(valid, token_bytes[safe_targets], 0)
                selected = loss2d[byte_lengths > 0]
                _require_finite_scored_losses(selected, "BPB evaluation")
                total_nats += selected.sum(dtype=torch.float64)
                total_bytes += byte_lengths.sum(dtype=torch.int64)
                if context_bos_id is not None:
                    positions = torch.arange(x.size(1), device=x.device)
                    starts = torch.where(x == context_bos_id, positions, 0).cummax(dim=1).values
                    prefixes = (positions - starts).reshape(-1)
                    for i, (lo, hi) in enumerate(zip((0, *edges), (*edges, x.size(1)))):
                        if lo >= x.size(1):
                            break
                        mask = (prefixes >= lo) & (prefixes < hi) & (byte_lengths > 0)
                        by_prefix[i, 0] += torch.where(mask, loss2d, 0).sum(dtype=torch.float64)
                        by_prefix[i, 1] += mask.sum()
        except Exception as error:
            batch_error = error
        _synchronize_eval_error(batch_error, f"BPB batch {batch_index} scoring failed")
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes <= 0:
        raise ValueError("BPB evaluation has zero valid target bytes across all ranks.")
    bpb = total_nats / (math.log(2) * total_bytes)
    if return_details:
        documents = torch.tensor(local_documents, dtype=torch.int64, device=device)
        max_batches = torch.tensor(local_batches, dtype=torch.int64, device=device)
        if world_size > 1:
            dist.all_reduce(documents, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_batches, op=dist.ReduceOp.MAX)
        details = {"bpb": bpb, "scored_bytes": total_bytes, "unique_documents": documents.item(),
                   "max_batches": max_batches.item()}
        if context_bos_id is not None:
            if world_size > 1:
                dist.all_reduce(by_prefix, op=dist.ReduceOp.SUM)
            details["prefix_loss"] = {
                str(lo): {"loss": nats / count, "targets": int(count)}
                for lo, (nats, count) in zip((0, *edges), by_prefix.tolist()) if count
            }
        return details
    return bpb


def _sft_scores(model, x, y, kwargs, positions, chunk_size, need_predictions, stop, stop_id):
    """Return aligned losses, optional token hits and the number of correct stops."""
    if not chunk_size:
        logits = model(x, **kwargs)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                 ignore_index=-1, reduction="none").reshape_as(y)
        if not need_predictions:
            return losses, None, logits[stop].argmax(dim=-1).eq(stop_id).sum()
        hits = logits.argmax(dim=-1).eq(y)
        return losses, hits, (hits & stop).sum()

    # The caller has established that at least one target is scored. Run the
    # causal trunk once, including masked context and packed document boundaries.
    states = model(x, logits_mode="hidden", **kwargs).flatten(0, 1)
    labels = y.reshape(-1)
    hits = torch.zeros_like(labels, dtype=torch.bool)
    losses = None
    for rows in positions.split(chunk_size):
        targets = labels.index_select(0, rows)
        logits = model._project_logits(states.index_select(0, rows))
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        chunk = F.cross_entropy(logits, targets, reduction="none")
        if losses is None:
            losses = chunk.new_zeros(labels.shape)
        losses.index_copy_(0, rows, chunk)
        # Avoid a data-dependent CUDA selection of EOS rows in every chunk.
        hits.index_copy_(0, rows, logits.argmax(dim=-1).eq(targets))
        del logits
    hits = hits.view_as(y)
    return losses.view_as(y), hits, (hits & stop).sum()


@torch.no_grad()
def evaluate_sft_metrics(model, batches, steps, token_bytes, assistant_end_id, *,
                         reset_document_positions=False, task_for_index=None, should_stop=None,
                         region_weights=None, content_accuracy=False, control_codes=None,
                         task_diagnostics=False, short_answer_tokens=16, eval_chunk_size=0):
    """Evaluate byte-normalized text plus all supervised and stop-token targets.

    A local rank may have no examples. Input and scoring failures are shared
    after each batch; only valid batches contribute to global reductions.
    A rank-synchronized should_stop callback can cancel evaluation without publishing partial metrics.
    Optional teacher-forced content accuracy uses supervised, byte-bearing tokens
    excluding EOS. A span begins after a gap, at a row start or on a new document.
    """
    setup_error = None
    try:
        if steps <= 0:
            raise ValueError("SFT evaluation requires at least one batch.")
        if type(eval_chunk_size) is not int or eval_chunk_size < 0:
            raise ValueError("SFT evaluation chunk size must be a nonnegative integer")
        if eval_chunk_size and not callable(getattr(model, "_project_logits", None)):
            raise ValueError("Chunked SFT evaluation requires the native vocabulary projection")
        device = model.get_device()
        batch_iter = iter(batches)
    except Exception as error:
        setup_error = error
    expert_parallel = bool(getattr(model, "expert_parallel", False))
    _synchronize_eval_error(setup_error, "SFT evaluation setup failed",
                            steps=(steps, task_diagnostics, short_answer_tokens if task_diagnostics else None,
                                   eval_chunk_size, content_accuracy, region_weights is not None, expert_parallel))
    task_stats = defaultdict(Counter) if task_diagnostics else None
    nats = torch.zeros(3, dtype=torch.float64, device=device)
    counts = torch.zeros(9 if content_accuracy else 5, dtype=torch.int64, device=device)
    if region_weights is not None:
        region_sums = torch.zeros(len(REGION_NAMES), dtype=torch.float64, device=device)
        region_counts = torch.zeros(len(REGION_NAMES), dtype=torch.int64, device=device)
    local_example_ids = set()
    local_exposure_verified = True
    local_answer_mask_verified = True
    end_of_batches = object()
    for batch_index in range(steps):
        if should_stop is not None and should_stop():
            return None
        batch_error = None
        exhausted = False
        forward = False
        try:
            batch = next(batch_iter, end_of_batches)
            exhausted = batch is end_of_batches
            if not exhausted:
                regions = None
                if task_diagnostics:
                    x, y, exposures, document_ids, answer_mask, regions, profile = batch
                elif len(batch) == 6 and region_weights is not None:
                    x, y, exposures, document_ids, answer_mask, regions = batch
                elif len(batch) == 5:
                    x, y, exposures, document_ids, answer_mask = batch
                elif len(batch) == 4:
                    x, y, exposures, document_ids = batch
                    answer_mask = None
                elif len(batch) == 3:
                    x, y, document_ids = batch
                    exposures, answer_mask = None, None
                else:
                    raise ValueError("SFT evaluation batches require targets and document IDs.")
                _validate_eval_batch_tensors(x, y, document_ids)
                if region_weights is not None:
                    if (not torch.is_tensor(regions) or regions.dtype != torch.int64 or regions.shape != y.shape
                            or ((regions < 0) | (regions >= len(REGION_NAMES))).any()
                            or not torch.equal(regions.ne(REGION_IDS["ignore"]), y.ne(-1))):
                        raise ValueError("SFT evaluation region IDs do not align with supervised targets")
                    if answer_mask is None or not torch.equal(answer_mask, regions.eq(REGION_IDS["answer"])):
                        raise ValueError("SFT evaluation answer mask does not match answer regions")
                if answer_mask is None:
                    local_answer_mask_verified = False
                elif (not torch.is_tensor(answer_mask) or answer_mask.dtype != torch.bool
                      or answer_mask.shape != y.shape):
                    raise ValueError("SFT answer_mask must be a bool tensor aligned with target IDs")
                elif (answer_mask & (y < 0)).any():
                    raise ValueError("SFT answer_mask includes ignored target positions")
                if exposures is None:
                    local_exposure_verified = False
                else:
                    for exposure in exposures:
                        if (not isinstance(exposure, (tuple, list)) or len(exposure) != 3
                                or type(exposure[1]) is not int or type(exposure[2]) is not int
                                or exposure[2] <= 0):
                            local_exposure_verified = False
                            continue
                        local_example_ids.add(exposure[1])
                if document_ids is None and reset_document_positions:
                    raise ValueError("RoPE position reset requires document IDs in every SFT batch.")
                if bool((y < -1).any().item()):
                    raise ValueError("SFT targets may only use -1 as the ignore index")
                valid = y >= 0
                positions = valid.reshape(-1).nonzero(as_tuple=True)[0] if eval_chunk_size else None
                target_count = positions.numel() if positions is not None else int(valid.sum().item())
                forward = target_count > 0
                if exposures is not None:
                    declared_targets = sum(exposure[2] for exposure in exposures
                                           if isinstance(exposure, (tuple, list)) and len(exposure) == 3
                                           and type(exposure[2]) is int and exposure[2] > 0)
                    if declared_targets != target_count:
                        local_exposure_verified = False
            if forward:
                kwargs = {}
                if document_ids is not None:
                    kwargs["document_ids"] = document_ids
                if reset_document_positions:
                    kwargs["reset_document_positions"] = True
                if control_codes is not None:
                    from nanochat.control import packed_control_levels
                    kwargs["control_level"] = packed_control_levels(control_codes, exposures, document_ids)
        except Exception as error:
            batch_error = error
        # EP dispatch uses all-to-all in the trunk. A rank with an exhausted
        # loader or no targets must not skip it while another rank enters it.
        if not _synchronize_eval_error(batch_error, f"SFT batch {batch_index} input failed",
                                       active=not exhausted, expert_forward=forward if expert_parallel else None):
            break
        batch_error = None
        try:
            if forward:
                stop_targets = y == assistant_end_id
                losses, correct, stop_hits = _sft_scores(
                    model, x, y, kwargs, positions, eval_chunk_size,
                    content_accuracy or task_diagnostics, stop_targets, assistant_end_id,
                )
                safe_targets = torch.where(valid, y, torch.zeros_like(y))
                byte_lengths = torch.where(valid, token_bytes[safe_targets], 0)
                text_targets = byte_lengths > 0
                _require_finite_scored_losses(losses[valid], "SFT evaluation")
                nats[0] += losses[text_targets].sum(dtype=torch.float64)
                nats[1] += losses[valid].sum(dtype=torch.float64)
                if answer_mask is not None:
                    nats[2] += losses[answer_mask].sum(dtype=torch.float64)
                counts[0] += byte_lengths.sum()
                counts[1] += target_count
                counts[2] += stop_targets.sum()
                counts[3] += stop_hits
                if content_accuracy or task_diagnostics:
                    content = text_targets & ~stop_targets
                if task_diagnostics:
                    from eval.task_supervision import collect
                    collect(task_stats, profile, exposures, y, losses, content, stop_targets, correct,
                            answer_mask, short_answer_tokens)
                if content_accuracy:
                    first = content.clone()
                    first[:, 1:] &= ~content[:, :-1]
                    if document_ids is not None:
                        first[:, 1:] |= content[:, 1:] & document_ids[:, 1:].ne(document_ids[:, :-1])
                    counts[5] += content.sum()
                    counts[6] += (correct & content).sum()
                    counts[7] += first.sum()
                    counts[8] += (correct & first).sum()
                if answer_mask is not None:
                    counts[4] += answer_mask.sum(dtype=torch.int64)
                if region_weights is not None:
                    region_sums += sum_region_losses(losses.to(torch.float64), regions)
                    region_counts += count_target_regions(regions)
        except Exception as error:
            batch_error = error
        _synchronize_eval_error(batch_error, f"SFT batch {batch_index} scoring failed")
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        if region_weights is not None:
            dist.all_reduce(region_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(region_counts, op=dist.ReduceOp.SUM)
        per_rank = [None] * dist.get_world_size()
        dist.all_gather_object(per_rank, (local_example_ids, local_exposure_verified,
                                          local_answer_mask_verified, task_stats))
    else:
        per_rank = [(local_example_ids, local_exposure_verified,
                     local_answer_mask_verified, task_stats)]
    example_ids = set().union(*(entry[0] for entry in per_rank))
    coverage_verified = all(entry[1] for entry in per_rank)
    answer_mask_verified = all(entry[2] for entry in per_rank)
    task_counts = {}
    if task_for_index is not None and coverage_verified:
        task_counts = dict(sorted(Counter(task_for_index(index) for index in example_ids).items()))
    bytes_total, targets_total, stop_total, stop_correct, answer_total, *extra = (
        int(value) for value in counts.tolist())
    if bytes_total <= 0 or targets_total <= 0:
        raise ValueError("SFT evaluation has zero valid target bytes or supervised targets across all ranks.")
    metrics = {
        "bpb": float(nats[0].item() / (math.log(2) * bytes_total)),
        "target_ce": float(nats[1].item() / targets_total),
        "assistant_end_accuracy": (stop_correct / stop_total if stop_total else None),
        "assistant_end_count": stop_total,
        "valid_targets": targets_total,
        "valid_bytes": bytes_total,
        "evaluated_examples": len(example_ids) if coverage_verified else None,
        "coverage_verified": coverage_verified,
        "task_counts": task_counts,
        "answer_mask_coverage_verified": answer_mask_verified,
        "answer_target_count": answer_total if answer_mask_verified else None,
        "answer_nll_nats": float(nats[2].item()) if answer_mask_verified else None,
        "answer_target_ce": (
            float(nats[2].item() / answer_total)
            if answer_mask_verified and answer_total else None
        ),
    }
    if content_accuracy:
        tokens, hits, starts, first_hits = extra
        metrics.update(content_token_count=tokens, content_token_accuracy=hits / tokens if tokens else None,
                       content_span_count=starts, content_first_token_accuracy=first_hits / starts if starts else None)
    if task_diagnostics:
        from eval.task_supervision import summarize
        metrics["teacher_forcing_by_task"] = summarize(entry[3] for entry in per_rank)
        metrics["short_answer_tokens"] = short_answer_tokens
    if region_weights is not None:
        metrics.update(regional_metrics(region_counts.tolist(), region_sums.tolist(), region_weights))
    return metrics
