"""Bounded on-policy rollouts with token, sequence and actor-critic updates."""
import math
from bisect import bisect_right
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanochat.rewards import NAMES
from .advantages import group_advantages
from .episodes import sample_group, stream_groups
from .agent_examples import task_key

DEFAULTS = dict(episode_budget=0, rollout_retries=0, policy_epochs=1, clip_low=.2, clip_high=.28, kl_coef=0., kl_target=0.,
                dynamic_retries=0, length_mode="sequence", normalize_tasks=False,
                difficulty_start=1., max_repeat=0, joint_policy=False, task_controls="{}",
                turn_discount=1., rollout_queue="", rollout_timeout=300., max_policy_lag=1,
                joint_rollout_audit=False, verified_bonus_only=False,
                overlong_buffer=0, overlong_penalty=1., gamma=1., gae_lambda=.95,
                value_clip=.2, value_coef=.5)


def add_options(parser):
    parser.add_argument("--verifier", choices=(*NAMES, "mixed"), default="exact")
    parser.add_argument("--advantage", choices=("center", "grpo", "rloo", "dapo", "gspo", "ppo"), default="grpo")
    for key, value in DEFAULTS.items():
        options = {"action":"store_true"} if type(value) is bool else {"type":type(value)}
        if key == "length_mode":
            options["choices"] = ("sequence", "mean", "token")
        default = None if key in ("policy_epochs", "dynamic_retries") else value
        parser.add_argument("--"+key.replace("_","-"), default=default, **options)


def check_options(parser, args):
    if not 0 <= args.rollout_retries <= 10:
        parser.error("Expected 0 to 10 rollout retries")
    if args.episode_budget < 0:
        parser.error("Episode budget must be nonnegative")
    if args.policy_epochs is None:
        args.policy_epochs = 2 if args.advantage in ("dapo", "gspo", "ppo") else 1
    if args.joint_policy and args.policy_epochs - 1 > args.max_policy_lag:
        parser.error("Policy epochs exceed --max-policy-lag. Reduce reuse or raise the lag limit")
    if args.joint_policy and (args.sampler != "uniform" or args.adaptive_tasks):
        parser.error("--joint-policy uses its own task and difficulty scheduler")
    if not 0 < args.turn_discount <= 1 or not 0 < args.rollout_timeout < math.inf:
        parser.error("Invalid turn discount or worker timeout")
    if not args.joint_policy and (args.task_controls != "{}" or args.turn_discount != 1.
                                  or args.rollout_queue or args.max_policy_lag != 1 or args.joint_rollout_audit):
        parser.error("Task controls, discount, rollout queue and joint rollout audit require --joint-policy")
    if args.rollout_queue and args.ffn_sharding:
        parser.error("Worker snapshots require unsharded model weights")
    if args.dynamic_retries is None:
        args.dynamic_retries = 1 if args.advantage == "dapo" else 0
    if args.overlong_buffer or args.overlong_penalty != 1.:
        if (args.advantage != "dapo" or not 1 <= args.overlong_buffer <= args.reply_budget
                or not 0 < args.overlong_penalty <= 1):
            parser.error("DAPO needs --overlong-buffer in [1, reply-budget] and --overlong-penalty in (0, 1]")
    if args.advantage == "gspo" and (args.length_mode != "sequence" or args.turn_discount != 1.):
        parser.error("GSPO requires one undiscounted advantage and one ratio per sequence")
    if args.advantage == "ppo":
        if (args.joint_policy or args.normalize_tasks or args.dynamic_retries or args.expert_parallel
                or args.continual_config or args.optimizer != "adamw" or getattr(args, "agent_audit", False)):
            parser.error("PPO requires AdamW and ordinary RLVR without group filtering, joint, EP, continual or agent audit")
        if (not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1
                or not 0 < args.value_clip < math.inf or not 0 < args.value_coef < math.inf
                or args.length_mode == "mean"):
            parser.error("Invalid PPO discounts, value clipping, value coefficient or token reduction")
    elif any(getattr(args, k) != DEFAULTS[k] for k in ("gamma", "gae_lambda", "value_clip", "value_coef")):
        parser.error("GAE and value head options require --advantage ppo")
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
        cache[id(dataset)] = sorted((tasks[task_key(ex)][4], i) for i, ex in enumerate(dataset))
    ordered = cache[id(dataset)]
    count = bisect_right(ordered, (limit, len(dataset)))
    if not count:
        raise ValueError("No eligible example for current difficulty")
    return dataset[ordered[rng.randrange(count)][1]]


def token_logps(model, example, device, *, actor_critic=None, temperature=1.):
    ids, labels = example
    if torch.is_tensor(ids):
        inputs, targets = ids, labels.squeeze(0)
    else:
        inputs, targets = torch.tensor([ids], device=device), torch.tensor(labels, device=device)
    if actor_critic is not None:
        return actor_critic(inputs, targets, temperature)
    mask = targets != -100
    logits = model(inputs)[0][mask].float()
    if temperature != 1.:
        logits = logits / temperature
    return -F.cross_entropy(logits, targets[mask], reduction="none")


def bounded_delta(delta):
    # Clamping +/-Inf directly could turn a broken trajectory into a finite update.
    return torch.where(torch.isfinite(delta), delta.clamp(-20, 20), torch.nan)


def clipped(logps, old, advantage, low, high, *, sequence=False):
    delta = logps - old
    if sequence:
        delta = delta.mean()
    ratio = bounded_delta(delta).exp()
    return -torch.minimum(ratio*advantage, ratio.clamp(1-low,1+high)*advantage)


def overlong_penalty(labels, budget, buffer, penalty):
    """Penalize the longest single reply. Prompt and observation spans reset the count."""
    longest = length = 0
    for token in labels:
        length = 0 if token == -100 else length + 1
        longest = max(longest, length)
    return penalty * min(1., max(0., (longest - (budget - buffer)) / buffer))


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
                  reference, beta, optimizer, observed=None, *, joint=None, splits=None, sampler=None, continual=None,
                  evidence=None, actor_critic=None):
    from .joint import InvalidReward, credit
    ppo = args.advantage == "ppo"
    gspo = args.advantage == "gspo"
    if ppo != (actor_critic is not None):
        raise ValueError("PPO requires an actor-critic training module")
    if ppo:
        from .advantages import terminal_gae
        from .actor_critic import value_loss
    trainable = actor_critic if ppo else model
    temperature = getattr(args, "temperature", 1.) if gspo or ppo or args.advantage == "dapo" else 1.
    if joint:
        joint.begin()

    def collect(item, generator):
        name, example = item
        values = (sampler if sampler is not None else model, tokenizer, example, generator,
                  limit, args, scorer, False, tasks)
        try:
            if evidence is not None:
                return sample_group(*values, audit=bool(joint), evidence=evidence)
            if joint:
                return sample_group(*values, audit=True)
            return sample_group(*values)
        except InvalidReward:
            # Let every rank reach the existing invalid-reward reduction.
            return None

    pending = list(zip(splits if joint else [None]*len(examples), examples, strict=True))
    if evidence is not None:
        slots = {id(item): i for i, item in enumerate(pending)}
    groups = []
    invalid_rewards = False
    attempts = 0
    for attempt in range(args.dynamic_retries+1):
        retry = []
        for item, samples in zip(pending, stream_groups(pending, collect, rng, args.prefetch_groups)):
            attempts += 1
            if samples is None:
                invalid_rewards = True
                continue
            name, ex = item
            task = tasks[task_key(ex)]
            if joint:
                try:
                    rewards, verified = joint.shape(name, samples, args.reply_budget, task[4])
                except InvalidReward:
                    invalid_rewards = True
                    continue
                domain, seqs, lengths = name, [s[0] for s in samples], [s[2] for s in samples]
            else:
                seqs, raw = zip(*samples)
                rewards = torch.tensor(raw, dtype=torch.float32)
                domain, lengths, verified = task[0], [(1,)]*len(seqs), int((rewards >= 1).sum())
            if observed is not None and attempt == 0:
                observed.append((rewards >= 1).float().mean().item())
            # Preserve the verification and scheduling counters before shaping.
            flat_scores = False
            if args.advantage == "dapo" and getattr(args, "overlong_buffer", 0):
                # Unequal lengths alone must not turn a group of equally wrong
                # completions into a positive reinforcement signal.
                flat_scores = rewards.max() == rewards.min()
                rewards = rewards - rewards.new_tensor([
                    overlong_penalty(labels, args.reply_budget, args.overlong_buffer, args.overlong_penalty)
                    for _, labels in seqs
                ])
            if not torch.isfinite(rewards).all():
                invalid_rewards = True
                continue
            if evidence is not None:
                tokens = sum(t != -100 for _, labels in seqs for t in labels)
                evidence.group(rewards, verified, tokens, slots[id(item)])
            if not ppo and (flat_scores or rewards.max() == rewards.min()):
                retry.append(item)
            else:
                groups.append((domain, seqs, rewards, lengths, verified))
        pending = retry
        if not pending:
            break

    active, sampled, invalid = group.totals((len(groups), attempts, invalid_rewards))
    if invalid:
        raise ValueError("Nonfinite rewards or invalid verifier score")
    if not active:
        if evidence is not None:
            evidence.policy()
        if joint:
            _, report = joint.finish(group, device)
            raise ValueError(f"No reward variation, refusing a zero-signal RLVR update: {report}")
        raise ValueError("No reward variation, refusing a zero-signal RLVR update")
    if joint:
        norms, summary = joint.finish(group, device)
        if getattr(args, "joint_rollout_audit", False):
            from .joint import reduce_rows
            local = {name: [0, 0, 0] for name in joint.names}
            for name, sequences, _, _, verified in groups:
                local[name][0] += 1
                local[name][1] += verified
                local[name][2] += sum(sum(token != -100 for token in sequence[1]) for sequence in sequences)
            reduced = reduce_rows([local[name] for name in joint.names], group, device)
            for name, (domain_groups, domain_hits, domain_tokens) in zip(joint.names, reduced, strict=True):
                summary.setdefault(name, {}).update(active_groups=int(domain_groups),
                                                    active_verified=int(domain_hits),
                                                    answer_tokens=int(domain_tokens))
    else:
        norms = scales([g[:3] for g in groups], group, device) if args.normalize_tasks else {}
    records = []
    ep = getattr(model, "expert_parallel", False)
    padding = 0
    if ep:
        # Every rank must participate in the same number of expert exchanges
        # even if all its sampled groups received constant rewards.
        local = len(groups) * args.group_size
        peak = torch.tensor(local, device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        padding = int(peak.item()) - local
    hits = 0
    for task, seqs, rewards, lengths, verified in groups:
        hits += verified
        if ppo:
            # No group centering. Compute token advantages from frozen values below.
            advantages = rewards
        else:
            method = "grpo" if gspo or args.advantage == "dapo" else args.advantage
            if norms and method == "grpo":
                method = "center"
            advantages = group_advantages(rewards, method) / norms.get(task, 1.)
        if evidence is not None:
            evidence.advantages.extend(advantages.tolist())
        for seq, adv, turns in zip(seqs, advantages.tolist(), lengths):
            if joint and not gspo:
                adv = credit(turns, adv, args.turn_discount, device)
            targets = None
            with torch.no_grad():
                if ppo:
                    old, values = token_logps(model, seq, device, actor_critic=actor_critic, temperature=temperature)
                    adv, returns = terminal_gae(values, adv, args.gamma, args.gae_lambda)
                    targets = (values, returns)
                else:
                    old = token_logps(model, seq, device, temperature=temperature) if args.policy_epochs > 1 else None
                ref = token_logps(reference, seq, device, temperature=temperature) if beta else None
            records.append((seq, adv, old, ref, task, targets))
    if ppo:
        signal = bool(records) and bool(torch.stack([adv.ne(0).any() for _, adv, *_ in records]).any())
        if not group.total(signal):
            raise ValueError("No PPO advantage signal, refusing a zero-signal update")
    if padding and args.policy_epochs > 1:
        with torch.no_grad():
            for _ in range(padding):
                token_logps(model, ([0], [0]), device)
    local_tokens = sum(sum(t != -100 for t in seq[1]) for seq,*_ in records)
    tokens, verified_hits = group.totals((local_tokens, hits))
    mode = "token" if ppo or args.advantage == "dapo" else "mean" if gspo else args.length_mode
    if not tokens:
        raise ValueError("No supervised policy tokens")
    denominator = tokens if mode == "token" else active*args.group_size
    for epoch in range(args.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        # Ranks may have different trajectory counts. Report faults at the
        # shared epoch boundary, never inside the variable-length loop.
        diagnostics = torch.zeros(3 if ppo else 2, device=device, dtype=torch.float64)
        kl_sum, invalid_loss = diagnostics[:2].unbind()
        if evidence is not None:
            policy_sum = torch.zeros_like(kl_sum)
            loss_sum = torch.zeros_like(kl_sum)
        if joint and beta:
            by_task = {n:[torch.zeros_like(kl_sum),0] for n in joint.names}
        from nanochat.stage_prefetch import batches, pair_plan
        # Only stage the current policy's sampled trajectories. Old and reference
        # log probabilities already live on the device and stay outside the queue.
        source = ((index, pair_plan([record[0]])[0]) for index, record in enumerate(records))
        for index, seq in batches(source, device):
            _, adv, old, ref, task, targets = records[index]
            output = token_logps(model, seq, device, actor_critic=actor_critic, temperature=temperature)
            if ppo:
                logps, prediction = output
            else:
                logps = output
            objective = clipped(logps, old if old is not None else logps.detach(), adv,
                                args.clip_low, args.clip_high, sequence=gspo)
            if ppo:
                error = value_loss(prediction, *targets, args.value_clip)
                diagnostics[2] += error.detach().double().sum()
                objective = objective + args.value_coef * error
            if evidence is not None:
                policy_sum += objective.detach().double().mean() if mode == "mean" else objective.detach().double().sum()
            if ref is not None:
                delta = bounded_delta(ref-logps)
                kl = delta.expm1()-delta
                kl_sum += kl.detach().double().sum()
                if joint:
                    by_task[task][0] += kl.detach().double().sum()
                    by_task[task][1] += kl.numel()
                objective = objective + (joint.state[task]["beta"] if joint else beta)*kl
            loss = objective.mean() if mode == "mean" else objective.sum()
            if evidence is not None:
                loss_sum += loss.detach().double()
            if group.size == 1:
                if not objective.numel() or not torch.isfinite(loss):
                    raise ValueError("Nonfinite policy loss or empty trajectory")
            else:
                invalid_loss.add_(~torch.isfinite(loss.detach()))
                if not objective.numel():
                    invalid_loss.add_(1)
            (loss / denominator).backward()
        if padding:
            # Do not count placeholder routes in adaptive bias updates.
            from .continual import evaluating
            with evaluating(model):
                for _ in range(padding):
                    (token_logps(model, ([0], [0]), device).sum() * 0.).backward()
        if group.size > 1:
            dist.all_reduce(diagnostics)
            if invalid_loss.item():
                optimizer.zero_grad(set_to_none=True)
                raise ValueError("Nonfinite policy loss or empty trajectory")
            for p in trainable.parameters():
                if p.requires_grad and p.grad is None:
                    p.grad = torch.zeros_like(p)
        observed = kl_sum.item()/tokens
        if evidence is not None:
            evidence.report["loss"] = loss_sum.item() / denominator
            evidence.policy(policy_sum.item() / denominator, observed, tokens)
        if joint:
            if beta:
                joint.adjust_kl(by_task, group, device, summary)
        else:
            beta = adapt(beta, observed, args.kl_target)
        if epoch+1 < args.policy_epochs:
            if continual:
                continual.mix(divisor=group.size)
            group.sync_gradients(trainable)
            if ep:
                from .parallel import clip_expert_gradients
                norm = clip_expert_gradients(model, 1.)
            else:
                norm = torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1., error_if_nonfinite=True)
            if (ppo or gspo or getattr(args, "overlong_buffer", 0)) and norm == 0:
                raise ValueError("No policy gradient, refusing a zero-signal update")
            if continual:
                continual.step(optimizer)
            else:
                optimizer.step()
    return beta, dict(active_groups=active, sampled_groups=sampled,
                      active_verified_fraction=verified_hits/(active*args.group_size),
                      kl=observed, policy_tokens=tokens,
                      **({"value_loss": diagnostics[2].item()/tokens} if ppo else {}),
                    **({"tasks":summary, "policy_lag":args.policy_epochs-1, "sampler":"queue" if getattr(args,"rollout_queue","") else "local"} if joint else {"kl_coef":beta}))
