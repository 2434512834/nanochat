"""Single-process CUDA trial. See docs/training-prefetch.md for the fixture contract."""

import json
import os
from pathlib import Path
import resource
import sys
from threading import Lock
from time import perf_counter

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes import policy
from nanochat.training_routes.continual import create
from scripts import stage_train, reward_train


def now():
    torch.cuda.synchronize()
    return perf_counter()


def modules(root, output, batch):
    torch.manual_seed(42)
    model, tok, _ = build_model(
        str(root / "warm"), 100, torch.device("cuda"), "eval", attention_backend="sdpa"
    )

    def data(split):
        return [
            json.loads(line)
            for line in (root / f"reward-{split}.jsonl").read_text().splitlines()
        ]

    train, valid = data("train"), data("validation")

    def features(rows):
        return reward_train.features(model, tok, rows, "pair", batch_size=batch)

    features(train[:8])
    torch.cuda.reset_peak_memory_stats()
    start = now()
    x = features(train)
    elapsed = now() - start
    y = features(valid)
    head = reward_train.fit(x, y, "pair", 4)
    end = now()
    result = dict(
        replies_s=2 * len(train) / elapsed,
        reward_pairs_s=(len(train) + len(valid)) / (end - start),
        reward_peak=torch.cuda.max_memory_allocated(),
    )
    torch.save((x, y, head["weight"], head["loss"]), output / "features.pt")
    model.train().requires_grad_(True)
    plan = dict(kd_weight=0, min_ratio=0.1, max_ratio=0.5, domains={})
    for name in ("old", "news"):
        for split in ("train", "validation"):
            (output / (name + split)).write_text(
                json.dumps(dict(text=name + " " + split + " examples"))
            )
        plan["domains"][name] = dict(
            train=name + "train",
            validation=name + "validation",
            max_drop=1,
            max_loss_increase=10,
        )
    path = output / "plan.json"
    path.write_text(json.dumps(plan))
    replay = create(path, model, tok, "base")
    opt = mixed_optimizer(model, lr=0.0001)
    inputs = torch.tensor([[1, 2, 3]], device="cuda")
    mix = 0.0
    history = []
    for i in range(24):
        if i == 4:
            torch.cuda.reset_peak_memory_stats()
            start = now()
        opt.zero_grad()
        model(inputs, inputs).backward()
        t = now()
        replay.mix()
        if i >= 4:
            mix += now() - t
        replay.step(opt)
        history.append(replay.last)
    result.update(
        replay_updates_s=20 / (now() - start),
        mix_ms=mix * 50,
        replay_peak=torch.cuda.max_memory_allocated(),
    )
    torch.save((model.state_dict(), opt.state_dict(), history), output / "replay.pt")
    return result


def train(output, trace=False, stop=0):
    sample, stream, update = (
        policy.sample_group,
        policy.stream_groups,
        policy.policy_update,
    )
    lock = Lock()
    running = peak = tokens = count = 0
    steps = []
    reservations = {}
    events = []
    step = 0

    def collect(*a, **kw):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        try:
            if trace:
                seeds = []

                class Recorder:
                    def randrange(self, n):
                        seed = a[3].randrange(n)
                        seeds.append(seed)
                        return seed

                samples = sample(*a[:3], Recorder(), *a[4:], **kw)
                reservations[id(samples)] = seeds
                return samples
            return sample(*a, **kw)
        finally:
            with lock:
                running -= 1

    def ordered(*a, **kw):
        nonlocal tokens, count
        for samples in stream(*a, **kw):
            count += len(samples)
            tokens += sum(sum(t != -100 for t in seq[1]) for seq, _ in samples)
            if trace:
                events.append(("group", reservations.pop(id(samples)), samples))
            yield samples

    def measured(*a, **kw):
        nonlocal peak, count, tokens, step
        step += 1
        peak = count = tokens = 0
        start = now()
        result = update(*a, **kw)
        elapsed = now() - start
        assert not running
        steps.append(
            dict(
                seconds=elapsed,
                peak=peak,
                rollouts=count,
                generated=tokens,
                **result[1],
            )
        )
        if trace:
            events.append(
                (
                    "update",
                    a[3].getstate(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state(),
                    result,
                )
            )
        return result

    if trace:
        create_opt, save = stage_train.make_optimizer, stage_train.save_checkpoint
        score, adv, backward = (
            policy.token_logps,
            policy.group_advantages,
            torch.Tensor.backward,
        )

        def optimizer(*a, **kw):
            opt = create_opt(*a, **kw)

            def before(opt, *_):
                events.append(
                    (
                        "step",
                        [
                            (
                                g["lr"],
                                [
                                    p.grad.detach().cpu().clone()
                                    if p.grad is not None
                                    else None
                                    for p in g["params"]
                                ],
                            )
                            for g in opt.param_groups
                        ],
                    )
                )

            opt.register_step_pre_hook(before)
            return opt

        def scoring(*a, **kw):
            value = score(*a, **kw)
            events.append(("logps", torch.is_grad_enabled(), value.detach().cpu()))
            return value

        def advantages(*a, **kw):
            value = adv(*a, **kw)
            events.append(("advantages", value.detach().cpu()))
            return value

        def loss(self, *a, **kw):
            events.append(("backward", self.detach().cpu()))
            return backward(self, *a, **kw)

        def checkpoint(*a, **kw):
            save(*a, **kw)
            # stage_train applies the final epoch's optimizer step outside policy_update.
            torch.save(events, output / f"trace{a[1]}.pt")
            events.clear()
            if a[1] == stop:
                os._exit(75)

        stage_train.make_optimizer, stage_train.save_checkpoint = optimizer, checkpoint
        policy.token_logps, policy.group_advantages, torch.Tensor.backward = (
            scoring,
            advantages,
            loss,
        )
        if "--resume-step" in sys.argv:
            step = int(sys.argv[sys.argv.index("--resume-step") + 1])
    policy.sample_group, policy.stream_groups, policy.policy_update = (
        collect,
        ordered,
        measured,
    )
    torch.cuda.reset_peak_memory_stats()
    stage_train.main("rlvr")
    times = steps[1:]
    elapsed = sum(s["seconds"] for s in times)
    return dict(
        steps=steps,
        generated_s=sum(s["generated"] for s in times) / elapsed,
        effective_s=sum(s["policy_tokens"] for s in times) / elapsed,
        updates_s=len(times) / elapsed,
        rollouts_s=sum(s["rollouts"] for s in times) / elapsed,
        rlvr_peak=torch.cuda.max_memory_allocated(),
    )


if __name__ == "__main__":
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    output.mkdir(parents=True, exist_ok=True)
    trace = os.getenv("TRACE") == "1"
    result = (
        {}
        if trace
        else modules(
            Path(sys.argv[sys.argv.index("--source-dir") + 1]).parent,
            output,
            int(os.getenv("REWARD_BATCH", "1")),
        )
    )
    result.update(train(output, trace, int(os.getenv("STOP_AFTER", "0"))))
    result.update(
        pid=os.getpid(), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    (output / "result.json").write_text(json.dumps(result, indent=2))
