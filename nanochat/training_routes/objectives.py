from collections import OrderedDict

import torch

from nanochat.stage_objectives import chunked_completion_logps, completion_logps
from .distillation import chunked_kd_loss, kd_loss, prepare_topk_teacher
from .byte_distillation import ByteTeacher
from .preference import (batched_preference_loss, chunked_kto_feedback, compact_response,
                         kto_feedback, preference_loss, response_spans)
from .teachers import TeacherMixture, project_positions


def make_objective(mode, model, reference, args, device):
    pref_chunk = getattr(args, "loss_chunk_size", 0) if mode == "dpo" else 0
    if type(pref_chunk) is not int or pref_chunk < 0:
        raise ValueError("Preference chunk size must be a nonnegative integer")
    chunk_size = getattr(args, "kd_chunk_size", 0)
    cross = getattr(args, "cross_tokenizer", False)
    # The held-out CPT objective intentionally omits the teacher and reports ordinary CE.
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("KD chunking requires a nonnegative integer")
    if chunk_size:
        if (mode not in ("distill", "cpt") or not getattr(args, "kd_active_only", False)
                or (reference is None and mode != "cpt") or isinstance(reference, ByteTeacher) != cross):
            raise ValueError("KD chunking requires supervised positions and an aligned teacher")
        if cross and (mode != "distill" or args.soft_weight != 1 or args.kd_loss not in ("forward", "reverse")):
            raise ValueError("Byte KD chunking requires forward/reverse KL and soft-weight 1")
    capacity = getattr(args, "reference_cache_size", 0)
    batch_pairs = getattr(args, "batch_preference_pairs", False)
    if batch_pairs:
        # A cached single-response baseline can break exact ties against a
        # batched policy. Padding can also change the MoE routing statistics.
        if (mode != "dpo" or args.preference not in ("dpo", "ipo", "orpo", "simpo")
                or capacity or getattr(args, "online_reward", None) or getattr(args, "expert_parallel", False)
                or any(net.config.experts or getattr(net, "expert_parallel", False)
                       for net in (model, reference) if net is not None)):
            raise ValueError("Batched preference scoring requires offline dense pairs without reference caching")
        if (args.preference in ("dpo", "ipo")) != (reference is not None):
            raise ValueError("Batched DPO/IPO require a reference, SimPO/ORPO are reference-free")
    if capacity:
        if (type(capacity) is not int or capacity < 0 or mode != "dpo" or args.preference not in ("dpo", "ipo")
                or getattr(args, "online_reward", None) or getattr(args, "expert_parallel", False)
                or reference is None or reference is model or getattr(reference, "expert_parallel", False)
                or reference.training or any(p.requires_grad for p in reference.parameters())):
            raise ValueError("Reference caching requires a frozen, offline DPO/IPO reference without EP")
        # Local to this objective and checkpoint. Never reuse scores across runs.
        reference_scores = OrderedDict()
        reference_owner = getattr(reference, "_cache_owner", None)

    def score(net, x, y, start, spans):
        flat_ce = getattr(args, "flat_completion_ce", False)
        if spans:
            states = compact_response(net(x, logits_mode="hidden"), spans)
            return chunked_completion_logps(net._project_logits, states, y, (y.size(1),),
                                            pref_chunk, flat_ce=flat_ce).squeeze(0)
        if start:
            # Keep the complete causal context, slicing only the final states.
            states = net(x, logits_mode="hidden")
            logits = net._project_logits(states[:, start:])
        else:
            logits = net(x)
        return completion_logps(logits, y[:, start:], flat_ce=flat_ce).squeeze(0)

    @torch.no_grad()
    def reference_score(ids, targets, x, y, start, spans):
        nonlocal reference_owner
        if not capacity:
            return score(reference, x, y, start, spans)
        if reference.training:
            raise ValueError("Cached reference must remain in evaluation mode")
        owner = getattr(reference, "_cache_owner", None)
        if owner is not reference_owner:
            reference_scores.clear()
            reference_owner = owner
        # The host labels include prompt, observation and EOS boundaries. Neither
        # prompt text nor a dataset index uniquely identifies a scored sequence.
        key = (tuple(ids), tuple(targets), start, getattr(args, "flat_completion_ce", False))
        if key in reference_scores:
            reference_scores.move_to_end(key)
            return reference_scores[key]
        value = score(reference, x, y, start, spans).detach()
        reference_scores[key] = value
        if len(reference_scores) > capacity:
            reference_scores.popitem(last=False)
        return value

    def objective(example, prepared=None):
        if mode == "dpo":
            if batch_pairs:
                return batched_preference_loss(model, reference, example, prepared, args, device)
            if args.preference == "kto":
                # Training is unary. Held-out pairs use both utilities to measure strict wins.
                signs = (example.info["desirable"],) if len(example) == 1 else (True, False)
                results = []
                for i, ((ids, targets), positive) in enumerate(zip(example, signs, strict=True)):
                    x, y = (prepared[i] if prepared is not None else
                            (torch.tensor([ids], device=device), torch.tensor([targets], device=device)))
                    if pref_chunk:
                        results.append(chunked_kto_feedback(model, reference, x, y, targets, positive,
                                                            args.beta, pref_chunk))
                        continue
                    start = next(j for j, label in enumerate(targets) if label != -100) if args.skip_prompt_logits else 0
                    def project(net):
                        return net._project_logits(net(x, logits_mode="hidden")[:, start:]) if start else net(x)
                    with torch.no_grad():
                        fixed = project(reference)
                    results.append(kto_feedback(project(model), fixed, y[:, start:], positive, args.beta))
                if len(results) == 1:
                    return results[0]
                good, bad = results
                return (good[0] + bad[0]) * .5, good[1] - bad[1]
            scores, baseline = [], []
            for i, (ids, targets) in enumerate(example):
                if prepared is None:
                    x, y = torch.tensor([ids], device=device), torch.tensor([targets], device=device)
                else:
                    x, y = prepared[i]
                start = 0
                spans = None
                if pref_chunk:
                    spans = response_spans(x, y, targets)
                    y = compact_response(y, spans)
                elif getattr(args, "skip_prompt_logits", False):
                    start = next((j for j, label in enumerate(targets) if label != -100), None)
                    if start is None:
                        raise ValueError("Preference example has no supervised targets")
                if reference is not None:
                    baseline.append(reference_score(ids, targets, x, y, start, spans))
                scores.append(score(model, x, y, start, spans))
            lengths = None
            if args.preference != "dpo":
                lengths = scores[0].new_tensor([sum(t != -100 for t in labels) for _, labels in example])
            return preference_loss(args.preference, torch.stack(scores),
                                   torch.stack(baseline) if baseline else None,
                                   args.beta, lengths, args.simpo_margin)

        ids, targets = example[0]
        if prepared is None:
            x, y = torch.tensor([ids], device=device), torch.tensor([targets], device=device)
        else:
            x, y = prepared[0]
        if reference is not None:
            positions = None
            if getattr(args, "kd_active_only", False):
                # The stage loader preserves the host labels. Avoid CUDA nonzero
                # and its data-dependent synchronization in the projection path.
                active = [i for i, token in enumerate(targets) if token != -100]
                if not active:
                    raise ValueError("KD example has no supervised targets")
                positions = torch.tensor(active, dtype=torch.long, device=x.device)
                y = y.flatten().index_select(0, positions)
            if isinstance(reference, ByteTeacher):
                return reference.loss(model, x, positions, example.info, args), None
            teacher_x, teacher_pos, teacher = x, positions, reference
            if args.soft_weight and getattr(args, "self_distill", None):
                prefix = example.info["teacher_prefix"]
                reply = ids[example.info["student_prefix_len"]:]
                teacher_x = torch.tensor([prefix + reply], device=x.device)
                teacher_pos = positions + (len(prefix) - example.info["student_prefix_len"])
            elif args.soft_weight and isinstance(reference, TeacherMixture):
                teacher = reference.for_task(getattr(example, "info", {}).get("teacher_task"))
            if chunk_size:
                return chunked_kd_loss(model, teacher, x, positions, y, teacher_x, teacher_pos, args), None
            teacher_logits = topk_target = None
            if args.soft_weight:
                with torch.no_grad():
                    if isinstance(teacher, TeacherMixture):
                        teacher_logits = teacher(teacher_x, positions=teacher_pos)
                    else:
                        teacher_logits = project_positions(teacher, teacher_x, teacher_pos)
                    if positions is not None and args.kd_loss == "topk":
                        # Only compress after position alignment and teacher mixing.
                        teacher_logits, topk_target = prepare_topk_teacher(teacher_logits, args)
            logits = project_positions(model, x, positions)
            return kd_loss(logits, teacher_logits, y, args, preselected=positions is not None,
                           topk_target=topk_target), None
        # GPT's native supervised loss uses -1 for ignored targets.
        labels = y.masked_fill(y == -100, -1)
        if mode == "distill" and getattr(args, "response_active_only", False):
            # pair_plan transfers this exact host label vector. Counting here
            # keeps CUDA nonzero and its synchronization out of the hot path.
            count = sum(t != -100 for t in targets)
            if not count:
                raise ValueError("Text teacher example has no supervised targets")
            if count < len(targets):
                return model(x, labels, sparse_lm_head_capacity=count,
                             sparse_lm_head_targets_verified=True), None
        return model(x, labels), None
    return objective
