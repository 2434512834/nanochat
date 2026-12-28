"""Offline exact A/B diagnostic. No checkpoint or training configuration is modified."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import mean, median, pstdev
import time

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.agent.inference import offline, report_file
from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.advantages import group_advantages
from nanochat.training_routes.policy import clipped, token_logps
from scripts.reward_train import _feature_inputs, features


def compare(model, tok, device, warmup, repeats):
    # Variable-length responses intentionally force right padding. This fixed
    # readout probes numerical equivalence, never correctness of the answers.
    rows = [dict(prompt="Report item " + str(i), response="item " + str(i) * (i+1), label=i%2)
            for i in range(8)]
    inputs = list(_feature_inputs(tok, rows, "outcome", model.config.sequence_len))

    def measure(size):
        actor = deepcopy(model)
        optimizer = mixed_optimizer(actor, lr=1e-4, weight_decay=0.)
        hidden, masks, independent = [], [], []

        def observe(module, args, output):
            offset = len(hidden)
            for values, ids, (source, start, end, _) in zip(output, args[0], inputs[offset:]):
                assert ids[:len(source)].tolist() == source
                assert not ids[len(source):].count_nonzero()
                hidden.append(values[:len(source)].cpu())
                # Match the producer device's reduction order.
                independent.append(values[start:end].float().mean(0).cpu())
                masks.append([start <= j < end for j in range(len(source))])

        hook = model.register_forward_hook(observe)
        try:
            pooled, labels = features(model, tok, rows, "outcome", batch_size=size)
        finally:
            hook.remove()
        assert len(hidden) == len(inputs)
        assert torch.equal(pooled, torch.stack(independent))
        reward = (pooled @ torch.linspace(-.5, .5, pooled.shape[-1])).sigmoid()
        advantage = group_advantages(reward, "grpo")
        if not advantage.ne(0).any():
            raise ValueError("No advantage signal")
        loss = torch.zeros((), device=device)
        for (ids, start, end, _), weight in zip(inputs, advantage):
            seq = (ids[:-1], [-100]*(start-1) + ids[start:])
            logps = token_logps(actor, seq, device)
            loss = loss + clipped(logps, logps.detach(), weight.to(device), .2, .28).mean()/len(rows)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        if norm <= 0:
            raise ValueError("Zero policy gradient")
        optimizer.step()
        changes = [a.detach().cpu() - b.detach().cpu() for a, b in zip(actor.parameters(), model.parameters())]
        if not any(x.ne(0).any() for x in changes):
            raise ValueError("No policy update")
        return dict(hidden=hidden, masks=list(map(torch.tensor, masks)),
                    features=[pooled], labels=[labels], reward=[reward], advantage=[advantage],
                    policy_loss=[loss.detach().cpu()], gradient=[p.grad.cpu() for p in actor.parameters()
                                                              if p.grad is not None], update=changes)

    one, eight = measure(1), measure(8)
    errors = {}
    for name in one:
        pairs = list(zip(one[name], eight[name], strict=True))
        errors[name] = dict(exact=all(torch.equal(a, b) for a, b in pairs),
                            max_abs=max((a.double()-b.double()).abs().max().item() for a, b in pairs))
    exact = all(item["exact"] for item in errors.values())
    timing = {}
    # Keep throughput separate from diagnostic hooks, backward and CPU snapshots.
    for size in (1, 8):
        times = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(warmup + repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            features(model, tok, rows, "outcome", batch_size=size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= warmup:
                times.append(len(rows)/(time.perf_counter()-start))
        timing[size] = dict(mean=mean(times), median=median(times), std=pstdev(times),
                            cv=pstdev(times)/mean(times), peak_bytes=torch.cuda.max_memory_allocated(device)
                            if device.type == "cuda" else None)
    return dict(exact=exact, differences=errors, samples_per_second=timing,
                comparable=exact, warmup=warmup, repeats=repeats, device=str(device))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Invalid timing window")
    offline()
    device = torch.device(args.device)
    model, tok, metadata = build_model(args.source_dir, args.source_step, device, "eval", attention_backend="sdpa")
    with report_file(args.report) as save:
        result = compare(model, tok, device, args.warmup, args.repeats)
        save(dict(result, checkpoint_id=metadata["checkpoint_id"]))
    if not result["exact"]:
        raise SystemExit("Not bitwise identical. Keep batch size 1.")


if __name__ == "__main__":
    main()
