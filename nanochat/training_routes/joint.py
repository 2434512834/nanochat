"""Task-local control for joint RLVR. All state is reduced before scheduling."""
import math

import torch
import torch.distributed as dist

from nanochat.rollout import InvalidReward
from .agent_examples import task_key
from .admission import parse_training_json


def reduce_rows(rows, group, device):
    if isinstance(rows[0][0], torch.Tensor):
        values = torch.stack((torch.stack([r[0] for r in rows]),
                              torch.tensor([r[1] for r in rows], dtype=torch.float64, device=device)), dim=1)
    else:
        values = torch.tensor(rows, dtype=torch.float64, device=device)
    if group.size > 1:
        dist.all_reduce(values)
    return values.tolist()


def credit(lengths, adv, gamma, device):
    """Discount terminal credit once per turn, never across observation tokens."""
    if len(lengths) == 1:
        return adv
    return torch.tensor([adv * gamma**(len(lengths)-i-1)
                         for i, n in enumerate(lengths) for _ in range(n)], device=device)


class JointControl:
    def __init__(self, datasets, args):
        self.names = sorted(datasets)
        self.bins = {}
        self.state = {}
        self.goals = {}
        controls = parse_training_json(args.task_controls)
        if not isinstance(controls, dict) or controls.keys() - set(self.names):
            raise ValueError("Unknown training split in --task-controls")
        for name in self.names:
            goal = dict(accuracy=.8, cost=.8, risk=.05, kl=args.kl_target)
            overrides = controls.get(name, {})
            if not isinstance(overrides, dict) or overrides.keys() - goal.keys():
                raise ValueError("Use accuracy, cost, risk or kl as task targets")
            goal.update(overrides)
            if any(type(v) not in (float,int) or not math.isfinite(v) or v < 0
                   or (k in ("accuracy", "risk") and v > 1) for k,v in goal.items()) or goal["kl"] and not args.kl_coef:
                raise ValueError("Invalid goal or missing KL reference")
            self.goals[name] = goal
            self.state[name] = dict(beta=args.kl_coef, rate=.5, cost_price=0., risk_price=.1,
                                    count=0, mean=0., m2=0., tiers=[.5]*3, visits=[0]*3)

    def weight(self, name):
        s, g = self.state[name], self.goals[name]
        return max(.25, min(3., 1 + g["accuracy"] - s["rate"] + s["cost_price"] + s["risk_price"]))

    def draw(self, name, dataset, tasks, rng, cap):
        if name not in self.bins:
            bins = [[],[],[]]
            for i, ex in enumerate(dataset):
                d = tasks[task_key(ex)][4]
                bins[min(2, int(d*3))].append((d,i))
            self.bins[name] = [sorted(b) for b in bins]
        from bisect import bisect_right
        bins = self.bins[name]
        sizes = [bisect_right(b, (cap,len(dataset))) for b in bins]
        s = self.state[name]
        # Prefer the learning frontier while keeping mass on all eligible bins.
        weights = [(.15 + 4*p*(1-p) + 1/math.sqrt(1+n)) if size else 0.
                   for p,n,size in zip(s["tiers"], s["visits"], sizes)]
        if not any(weights):
            raise ValueError(f"No eligible difficulty for {name}")
        tier = rng.choices(range(3),weights=weights,k=1)[0]
        return dataset[bins[tier][rng.randrange(sizes[tier])][1]]

    def shape(self, name, samples, budget, difficulty):
        s = self.state[name]
        rewards, hits = [], 0
        row = self.stats[name]
        tier = min(2, int(difficulty*3))
        for _, raw, lengths, issue, bonus in samples:
            if not 0 <= raw <= 1 or not 0 <= bonus <= .25:
                raise InvalidReward("Invalid verifier or reward-model score")
            hit = int(raw == 1 and not issue)
            hits += hit
            disagreement = not hit and bonus >= .2
            risk = int(bool(issue) or disagreement)
            cost = sum(lengths)/budget
            # Auxiliary rewards can only improve independently verified successes.
            reward = raw + hit*(.2 + bonus) - s["cost_price"]*cost - s["risk_price"]*risk
            rewards.append(max(1.,reward) if hit else min(.999,reward))
            row[0] += 1
            row[1] += hit
            row[2] += cost
            row[15] += sum(lengths)
            row[3] += risk
            row[4] += int(disagreement)
            row[5] += int(issue == "suspicious")
            row[6] += int(issue == "loop")
            row[7] += rewards[-1]
            row[8] += rewards[-1]**2
            row[9+2*tier] += 1
            row[10+2*tier] += hit
        return torch.tensor(rewards,dtype=torch.float32), hits

    def begin(self):
        self.stats = {n:[0.]*16 for n in self.names}

    def finish(self, group, device):
        summary, scales = {}, {}
        rows = reduce_rows([self.stats[n] for n in self.names],group,device)
        for name, row in zip(self.names, rows):
            count,hits,cost,risk,conflict,suspicious,loops,total,square = row[:9]
            s,g = self.state[name],self.goals[name]
            if not count:
                continue
            s["rate"] = .9*s["rate"]+.1*hits/count
            for key, observed in (("cost",cost/count),("risk",risk/count)):
                price = key+"_price"
                s[price] = min(.5,max(0.,s[price]+.05*(observed-g[key])))
            for i in range(3):
                size, solved = row[9+2*i:11+2*i]
                if size:
                    s["tiers"][i] = .8*s["tiers"][i]+.2*solved/size
                    s["visits"][i] += int(size)
            delta = total/count-s["mean"]
            combined = count+s["count"]
            s["m2"] += max(0.,square-total**2/count) + delta**2*s["count"]*count/combined
            s["mean"] += delta*count/combined
            s["count"] = int(combined)
            scales[name] = max(.05, math.sqrt(s["m2"]/combined))
            summary[name] = dict(attempts=int(count), accuracy=hits/count, reward_mean=total/count, cost=cost/count,
                                 generated_tokens=int(row[15]),
                                 risk=risk/count, conflicts=int(conflict), suspicious=int(suspicious),
                                 loops=int(loops), scale=scales[name], weight=self.weight(name),
                                 tiers=list(s["tiers"]), cost_price=s["cost_price"], risk_price=s["risk_price"])
        return scales,summary

    def adjust_kl(self, totals, group, device, summary):
        from .policy import adapt
        rows = reduce_rows([totals[n] for n in self.names],group,device)
        for name,(total,count) in zip(self.names,rows):
            if count:
                s = self.state[name]
                s["beta"] = adapt(s["beta"],total/count,self.goals[name]["kl"])
                summary[name].update(kl=total/count, kl_coef=s["beta"])


def check_retention(best, current, args):
    failures = []
    for split, baseline in best.items():
        for key, anchor in baseline.items():
            value = current[split][key]
            loss = key == "loss"
            if not math.isfinite(value) or (value-anchor > args.max_loss_drift if loss
                                             else anchor-value > args.max_retention_drop):
                failures.append(f"{split}.{key}")
    if not failures:
        for split, baseline in best.items():
            for key, anchor in baseline.items():
                baseline[key] = (min if key == "loss" else max)(anchor, current[split][key])
    return failures
