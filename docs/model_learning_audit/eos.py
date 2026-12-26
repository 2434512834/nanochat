"""Score the first token of every supervised assistant turn in the three files."""

from collections import Counter
from nanochat.training_routes.encoding import encode_row
from runner import load, padded, DEVICE, O, Z, END, torch, json


def dataset(t, file):
    start = t.encode_special("<|assistant_start|>")
    end = t.encode_special(END)
    body = ends = rows = empty = 0
    prompts = {}
    spans = []
    targets = Counter()
    for line in file.open():
        row = json.loads(line)
        (((x, y),),) = encode_row(row, "distill", t, 4096)
        q = t.render_for_completion(row)
        a = row["messages"][-1]["content"]
        assert q == x[: len(q)] and y[len(q) - 1 :] == t.encode(a) + [end]
        text = json.dumps(row["messages"][:-1], sort_keys=True)
        assert prompts.setdefault(tuple(q), text) == text
        rows += 1
        empty += int(not a)
        ends += y.count(end)
        body += sum(j not in (-100, end) for j in y)
        for i, v in enumerate(x):
            if v == start and y[i] != -100:
                spans.append((x[: i + 1], y[i]))
                targets[y[i]] += 1
    assert ends == len(spans)
    return dict(
        rows=rows,
        unique=len(prompts),
        empty=empty,
        body=body,
        ends=ends,
        ratio=ends / (ends + body),
        first=targets,
        first_end=targets[end],
        max_prefix=max(len(x) for x, y in spans),
    ), sorted(spans, key=lambda p: len(p[0]))


@torch.inference_mode()
def score(m, t, data):
    m.eval()
    stats = []
    alltop = Counter()
    stop = t.encode_special(END)
    for i in range(0, len(data), 32):
        chunk = data[i : i + 32]
        x = padded([r[0] for r in chunk], t.get_bos_token_id())
        y = torch.tensor([r[1] for r in chunk], device=DEVICE)
        ix = torch.arange(len(chunk), device=DEVICE)
        pos = torch.tensor([len(r[0]) - 1 for r in chunk], device=DEVICE)
        z = m._project_logits(m(x, logits_mode="hidden")[ix, pos]).float()
        pred = z.argmax(-1)
        p = z.softmax(-1)
        alltop.update(pred.tolist())
        gold = z[ix, y]
        stopz = z[:, stop]
        stats.append(
            torch.stack(
                [
                    p[ix, y],
                    p[:, stop],
                    1 + (z > gold[:, None]).sum(-1),
                    1 + (z > stopz[:, None]).sum(-1),
                    (pred == stop).float(),
                    (pred == y).float(),
                    stopz - gold,
                    gold,
                    stopz,
                    -(p * z.log_softmax(-1)).sum(-1),
                    z.amin(-1),
                    z.amax(-1),
                    z.mean(-1),
                    z.std(-1),
                ],
                -1,
            )
        )
    keys = "p_gold p_end rank end_rank stop_rate accuracy gap gold end entropy min max mean std".split()
    s = torch.cat(stats).cpu()
    return dict(
        top=alltop,
        avg=dict(zip(keys, s.mean(0).tolist())),
        quantiles=dict(
            zip(
                keys,
                torch.quantile(
                    s, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]), dim=0
                ).T.tolist(),
            )
        ),
    )


if __name__ == "__main__":
    m, t = load()
    tasks = {}
    result = {"datasets": {}, "models": {}}
    for file in ["compact/train", "sft/train", "sft/validation"]:
        result["datasets"][file], tasks[file] = dataset(
            t, Z / "dataset" / (file + ".jsonl")
        )
        print(file, len(tasks[file]))
    for name in [
        "random",
        "base",
        "800",
        "3000",
        "positive8",
        "detach128",
        "original128",
    ]:
        m, t = load(name)
        result["models"][name] = {k: score(m, t, v) for k, v in tasks.items()}
        print(name, result["models"][name]["sft/validation"]["avg"])
        (O / "eos.json").write_text(json.dumps(result, allow_nan=False))
