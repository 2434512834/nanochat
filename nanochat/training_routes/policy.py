"""Optional on-policy group training with bounded retries and clipped token updates."""
import math
from bisect import bisect_right
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanochat.rewards import NAMES
from .advantages import group_advantages
from .episodes import prompt, sample_group, stream_groups

DEFAULTS = dict(policy_epochs=1, clip_low=.2, clip_high=.28, kl_coef=0., kl_target=0.,
                dynamic_retries=0, length_mode="sequence", normalize_tasks=False,
                difficulty_start=1., max_repeat=0)


def add_options(parser):
    parser.add_argument("--verifier", choices=(*NAMES, "mixed"), default="exact")
    parser.add_argument("--advantage", choices=("center", "grpo", "rloo", "dapo"), default="grpo")
    for key, value in DEFAULTS.items():
        options = {"action":"store_true"} if type(value) is bool else {"type":type(value)}
        if key == "length_mode":
            options["choices"] = ("sequence", "mean", "token")
        default = None if key in ("policy_epochs", "dynamic_retries") else value
        parser.add_argument("--"+key.replace("_","-"), default=default, **options)


def check_options(parser, args):
    if args.policy_epochs is None:
        args.policy_epochs = 2 if args.advantage == "dapo" else 1
    if args.dynamic_retries is None:
        args.dynamic_retries = 1 if args.advantage == "dapo" else 0
    if args.difficulty_start < 1 and args.sampler != "uniform":
        parser.error("Difficulty scheduling requires uniform sampling within the eligible pool")
    if (args.policy_epochs < 1 or args.dynamic_retries < 0 or args.max_repeat < 0
            or not 0 <= args.difficulty_start <= 1 or not 0 < args.clip_low < 1
            or not 0 < args.clip_high <= 1 or min(args.kl_coef,args.kl_target) < 0
            or not math.isfinite(args.kl_coef + args.kl_target)
            or args.kl_target and not args.kl_coef):
        parser.error("Invalid policy options. Adaptive KL needs a positive --kl-coef")


def choose_difficulty(dataset, rng, tasks, update, args, cache):
    limit = args.difficulty_start + (1-args.difficulty_start) * (update-1)/max(1,args.steps-1)
    if id(dataset) not in cache:
        cache[id(dataset)] = sorted((tasks[prompt(ex)][4], i) for i, ex in enumerate(dataset))
    ordered = cache[id(dataset)]
    count = bisect_right(ordered, (limit, len(dataset)))
    if not count:
        raise ValueError("No eligible example for current difficulty")
    return dataset[ordered[rng.randrange(count)][1]]


def token_logps(model, example, device):
    ids, labels = example
    targets = torch.tensor(labels, device=device)
    mask = targets != -100
    logits = model(torch.tensor([ids], device=device))[0][mask].float()
    return -F.cross_entropy(logits, targets[mask], reduction="none")


def clipped(logps, old, advantage, low, high):
    ratio = (logps-old).clamp(-20,20).exp()
    return -torch.minimum(ratio*advantage, ratio.clamp(1-low,1+high)*advantage)


def adapt(beta, observed, target):
    if not target:
        return beta
    return max(1e-8, min(100., beta * math.exp(.2*max(-1.,min(1., observed/target-1)))))


def scales(groups, group, device):
    stats = torch.zeros((len(NAMES),3), dtype=torch.float64, device=device)
    for name, _, rewards in groups:
        r = rewards.double().to(device)
        stats[NAMES.index(name)] += torch.stack((r.new_tensor(r.numel()),r.sum(),r.square().sum()))
    if group.size > 1:
        dist.all_reduce(stats)
    count, total, square = stats.cpu().T
    count = count.clamp_min(1)
    return dict(zip(NAMES, (square/count-(total/count).square()).clamp_min(1e-8).sqrt().tolist()))


def policy_update(model, tokenizer, examples, rng, limit, args, scorer, tasks, group, device,
                  reference, beta, optimizer, observed=None):
    def collect(example, generator):
        samples = sample_group(model, tokenizer, example, generator, limit, args, scorer, False, tasks)
        seqs, rewards = zip(*samples)
        return tasks[prompt(example)][0], seqs, torch.tensor(rewards, dtype=torch.float32)

    pending = examples
    groups = []
    attempts = 0
    for _ in range(args.dynamic_retries+1):
        retry = []
        for ex, result in zip(pending, stream_groups(pending, collect, rng, args.prefetch_groups)):
            attempts += 1
            rewards = result[2]
            if observed is not None and pending is examples:
                observed.append((rewards >= 1).float().mean().item())
            if not torch.isfinite(rewards).all():
                raise ValueError("Nonfinite rewards")
            if rewards.max() == rewards.min():
                retry.append(ex)
            else:
                groups.append(result)
        pending = retry
        if not pending:
            break

    active = group.total(len(groups))
    if not active:
        raise ValueError("No reward variation, refusing a zero-signal RLVR update")
    norms = scales(groups, group, device) if args.normalize_tasks else {}
    records = []
    hits = 0
    for task, seqs, rewards in groups:
        hits += int((rewards >= 1).sum())
        method = "grpo" if args.advantage == "dapo" else args.advantage
        if norms and method == "grpo":
            method = "center"
        advantages = group_advantages(rewards, method) / norms.get(task, 1.)
        for seq, adv in zip(seqs, advantages.tolist()):
            with torch.no_grad():
                old = token_logps(model, seq, device) if args.policy_epochs > 1 else None
                ref = token_logps(reference, seq, device) if beta else None
            records.append((seq,adv,old,ref))
    tokens = group.total(sum(sum(t != -100 for t in seq[1]) for seq,*_ in records))
    mode = "token" if args.advantage == "dapo" else args.length_mode
    denominator = tokens if mode == "token" else active*args.group_size
    for epoch in range(args.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        kl_sum = torch.zeros((), device=device, dtype=torch.float64)
        for seq, adv, old, ref in records:
            logps = token_logps(model, seq, device)
            objective = clipped(logps, old if old is not None else logps.detach(), adv,
                                args.clip_low, args.clip_high)
            if ref is not None:
                delta = (ref-logps).clamp(-20,20)
                kl = delta.expm1()-delta
                kl_sum += kl.detach().double().sum()
                objective = objective + beta*kl
            loss = objective.mean() if mode == "mean" else objective.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy loss")
            (loss / denominator).backward()
        if group.size > 1:
            dist.all_reduce(kl_sum)
            for p in model.parameters():
                if p.requires_grad and p.grad is None:
                    p.grad = torch.zeros_like(p)
        observed = kl_sum.item()/tokens
        beta = adapt(beta, observed, args.kl_target)
        if epoch+1 < args.policy_epochs:
            group.sync_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return beta, dict(active_groups=active, sampled_groups=group.total(attempts),
                      active_verified_fraction=group.total(hits)/(active*args.group_size),
                      kl=observed, kl_coef=beta, policy_tokens=tokens)
