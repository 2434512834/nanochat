"""Validation metrics shared by training entry points."""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_stage(
    examples, *, model, mode, validation_objective, example_weight, tokenizer, limit, args, rollout, tasks, domains=None
):
    from nanochat.training_routes.agent_examples import task_key
    from nanochat.training_routes.continual import evaluating

    with evaluating(model):
        total_loss, correct, count = 0.0, 0.0, 0
        margin_sum, wins, ties = 0.0, 0, 0
        by_verifier = {}
        by_domain = {}
        if mode == "rlvr":
            from nanochat.training_routes.parallel import rollout_model
            policy = rollout_model(model)
        for example in examples:
            if mode == "rlvr":
                hit = rollout(policy, tokenizer, example, None, limit, args, evaluate=True)
                correct += hit
                totals = by_verifier.setdefault(tasks[task_key(example)][0], [0, 0])
                totals[0] += hit
                totals[1] += 1
                if domains is not None:
                    bucket = by_domain.setdefault(domains[task_key(example)], [0,0])
                    bucket[0] += hit
                    bucket[1] += 1
            loss, margin = validation_objective(example)
            weight = example_weight(example)
            total_loss += loss.double() * weight
            count += weight
            if margin is not None:
                wins += margin.gt(0).long()
                margin_sum += margin.double()
                ties += margin.eq(0).long()
        if count <= 0:
            raise ValueError("Validation has no supervised targets")
        metrics = {"loss": float(total_loss) / count}
        if mode == "rlvr":
            metrics["verified_accuracy"] = correct / len(examples)
            for name,(hits,size) in by_domain.items():
                metrics[f"domain_accuracy_{name}"] = hits/size
            if args.verifier == "mixed":
                for name, (hits, size) in by_verifier.items():
                    metrics[f"verified_accuracy_{name}"] = hits / size
        if mode == "dpo":
            wins, ties = int(wins), int(ties)
            metrics["preference_accuracy"] = (wins + 0.5 * ties) / count
            metrics["preference_win_rate"] = wins / count
            metrics["preference_count"] = count
            metrics["preference_decisive_count"] = count - ties
            metrics["preference_margin"] = float(margin_sum) / count
            metrics["preference_tie_rate"] = ties / count
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Nonfinite validation metric")
        return metrics


@torch.no_grad()
def evaluate_post(model, valid, general, beta, *, domain_bytes=None):
    from scripts.post_train import margin, nll

    was_training = model.training
    model.eval()
    try:
        total = math.fsum(nll(model, x).item() for x, _ in general)
        result = {"general_bpb": total / (math.log(2) * sum(size for _, size in general))}
        if valid[0][1] is not None:
            gaps = torch.stack([margin(model, pair) for pair, _ in valid])
            reference = gaps.new_tensor([ref for _, ref in valid])
            rewards = beta * (gaps - reference)
            result.update(
                chosen_win_rate=(gaps > 0).float().mean().item(),
                reward_accuracy=(rewards > 0).float().mean().item(),
                reward_margin=rewards.mean().item(),
                loss=-F.logsigmoid(rewards).mean().item(),
            )
        else:
            # Aggregate over supervised targets, including assistant_end for KD.
            total = math.fsum(nll(model, examples[0]).item() for examples, _ in valid)
            count = sum(t != -1 for examples, _ in valid for t in examples[0][1])
            result["loss"] = total / count
            if domain_bytes is not None:
                result["domain_bpb"] = total / (math.log(2) * domain_bytes)
        return result
    finally:
        model.train(was_training)
