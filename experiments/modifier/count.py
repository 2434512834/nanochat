"""Small Chinese adjective-count intervention, run as a module in WSL."""
import json
import re
from pathlib import Path
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch import nn
from torch.nn import functional as F
from nanochat.gpt import GPT, GPTConfig, norm

root = Path(__file__).parent
torch.set_num_threads(2)
items = """天空 湛蓝 广阔
草原 碧绿 辽阔
湖水 清澈 平静
小溪 清澈 凉爽
花朵 娇艳 芬芳
树林 茂密 幽静
街道 宽阔 整洁
房间 明亮 整洁
大海 湛蓝 辽阔
山村 宁静 美丽
庭院 幽静 雅致
大厅 宽敞 明亮""".splitlines()
rows = []
lex = set()
for i, line in enumerate(items):
    noun, a, b = line.split()
    lex.update([a, b])
    for j, verb in enumerate(("描述", "介绍", "说说", "写写")):
        for n, (style, prefix) in enumerate(zip(("只报名称", "突出一点", "丰富一些"),
                                                ("", a+"的", a+"而"+b+"的"))):
            rows.append(dict(split="test" if (i+j)%4 == 0 else "train",
                             prompt=f"问：{verb}{noun}，{style}。答：", count=n,
                             answer=prefix+noun+"。", noun=noun))
assert len({len(r["prompt"]) for r in rows}) == 1
chars = ["_"] + sorted(set("".join(r["prompt"]+r["answer"] for r in rows)))
P = len(rows[0]["prompt"])


def data(split):
    group = [r for r in rows if r["split"] == split]
    x = torch.zeros(len(group), 24, dtype=torch.long)
    for j, r in enumerate(group):
        ids = [chars.index(c) for c in r["prompt"]+r["answer"]]
        x[j, :len(ids)] = torch.tensor(ids)
    return group, x, torch.tensor([r["count"] for r in group])


class Plan(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(64, 3)
        self.emb = nn.Embedding(3, 64)
        self.force = None

    def inject(self, module, args, x):
        self.logits = self.head(norm(x[:, P-1]))
        probs = self.logits.softmax(-1)
        if self.force is not None:
            probs = F.one_hot(self.force, 3).float()
        delta = probs @ self.emb.weight
        return torch.cat([x[:, :P-1], x[:, P-1:] + delta[:, None]], dim=1)


def experiment(seed, kind):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(sequence_len=24, vocab_size=len(chars), n_layer=3,
                      n_head=2, n_kv_head=2, n_embd=64, compute_dtype="float32"))
    m.init_weights()
    if kind != "base":
        m.plan = Plan()
        m.transformer.h[1].register_forward_hook(m.plan.inject)
    opt = mixed_optimizer(m, lr=0.003)
    _, x, n = data("train")
    rng = torch.Generator().manual_seed(seed)
    for step, idx in enumerate(torch.randint(len(x), (32, 200), generator=rng).T):
        batch = x[idx].clone()
        if kind != "base":
            goal = (n[idx]+1+(step//2)%2)%3 if kind == "paired" else n[idx]
            m.plan.force = goal if step % 2 == 0 else None
            if m.plan.force is not None:
                batch[:, P:] = x[idx//3*3+goal, P:]
        logits = m(batch)[:, P-1:-1]
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, P:].flatten(), ignore_index=0)
        if kind != "base":
            loss = loss + 0.2*F.cross_entropy(m.plan.logits, n[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    group, x, n = data("test")
    with torch.no_grad():
        for mode in (["auto", "override", "reverse"] if kind != "base" else ["auto"]):
            target = (n+["auto", "override", "reverse"].index(mode))%3
            if kind != "base":
                m.plan.force = None if mode == "auto" else target
            buf = torch.zeros_like(x)
            buf[:, :P] = x[:, :P]
            for t in range(P, 24):
                buf[:, t] = m(buf)[:, t-1].argmax(-1)
            for j, (r, ids, goal) in enumerate(zip(group, buf.tolist(), target.tolist())):
                s = "".join(chars[c] for c in ids[P:])
                ans = s.split("。")[0] + ("。" if "。" in s else "")
                adj = re.findall("|".join(sorted(lex)), ans)
                ref = group[j//3*3+goal]["answer"]
                yield dict(seed=seed, model=kind, mode=mode, prompt=r["prompt"],
                           goal=goal, generated=ans, expected=ref, count_ok=len(adj)==goal,
                           noun_ok=ans.endswith(r["noun"]+"。"), exact=ans==ref)


if __name__ == "__main__":
    def save(name, records):
        (root/name).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n"
                                      for r in records), encoding="utf8")

    save("dialogue.jsonl", rows)
    results = []
    for seed in (11, 22, 33):
        for kind in ("base", "plan", "paired"):
            results.extend(experiment(seed, kind))
    save("generated.jsonl", results)
    for kind, mode in sorted({(r["model"], r["mode"]) for r in results}):
        subset = [r for r in results if (r["model"], r["mode"]) == (kind, mode)]
        print(kind, mode, len(subset), [sum(r[k] for r in subset)
                                      for k in ("count_ok", "noun_ok", "exact")])
