"""Common unseen inputs across model families. No references enter greedy decoding."""

from runner import (
    torch,
    json,
    O,
    Z,
    load,
    encode,
    examples,
    assess,
    DEVICE,
    F,
    build_model,
    resolve_precision_policy,
    splits,
    padded,
)
from nanochat.training_routes.encoding import encode_row
from nanochat.model_config import bind_model_config
from nanochat.checkpoint_manager import save_checkpoint
from transfer import make
from pipeline import trace
import sys


@torch.inference_mode()
def vl(m, t):
    rows = []
    for line in (Z / "dataset/sft/validation.jsonl").open():
        (((x, y),),) = encode_row(json.loads(line), "distill", t, 4096)
        rows.append((x, y))
    rows.sort(key=lambda a: len(a[0]))
    total = count = 0
    for i in range(0, len(rows), 16):
        group = rows[i : i + 16]
        x = padded([r[0] for r in group], t.get_bos_token_id())
        y = padded([r[1] for r in group], -100)
        valid = y != -100
        hidden = m(x, logits_mode="hidden")
        logits = m._project_logits(hidden[valid])
        total += float(F.cross_entropy(logits.float(), y[valid], reduction="sum"))
        count += int(valid.sum())
    return dict(n=count, loss=total / count)


def common(name):
    where = O.parent / name
    if name in ("replay_exact", "replay_original", "fair640", "replay_full"):
        steps = {"fair640": 640, "replay_full": 3000}
        m, t, meta = build_model(
            where,
            steps.get(name, 800),
            DEVICE,
            "eval",
            attention_backend="sdpa",
            precision_policy=resolve_precision_policy(DEVICE, "float32"),
        )
        (O / (name + "_meta.json")).write_text(
            json.dumps(
                dict(
                    after=meta["stage_training"]["after"],
                    source=meta["stage_training"]["source"],
                    uid=meta["checkpoint_id"],
                    precision=meta["precision_policy"],
                )
            )
        )
        if name == "fair640":
            (O / "fair640_pipeline.json").write_text(
                json.dumps(trace(name, 640, "原样复制：a0d", "a0d"), ensure_ascii=False)
            )
    else:
        m, t = load(name)
    m.eval()
    if name == "varied":
        path = O / "checkpoints" / name
        if not (path / "meta_001080.json").exists():
            save_checkpoint(
                path,
                1080,
                m.state_dict(),
                None,
                {
                    **bind_model_config(m.config),
                    "purpose": "diagnostic-only",
                    "experiment": name,
                    "step": 1080,
                    "previous_steps": 1200,
                },
                tokenizer=t,
            )
        mm, t, _ = build_model(
            path,
            1080,
            DEVICE,
            "eval",
            attention_backend="sdpa",
            precision_policy=resolve_precision_policy(DEVICE, "float32"),
        )
        assert all(
            torch.equal(v, mm.state_dict()[k]) for k, v in m.state_dict().items()
        )
        m = mm
    split = splits(t, "copy", 128)
    sets = {k: split[k] for k in ("train", "unseen", "longer")}
    for task in ("copy", "digits", "reverse", "case"):
        test = make(task, 8)(t)
        for key in ("unseen", "both"):
            sets[task + "_" + key] = test[key][:64]
    for task in ("retell", "shorten"):
        sets[task] = [encode(t, p) for p in examples(task, 12, True)]
    report = {k: assess(m, t, rows) for k, rows in sets.items()}
    (O / ("routes_" + name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False)
    )
    print(name, [(k, v["correct"]) for k, v in report.items()], flush=True)
    report["validation"] = vl(m, t)
    (O / ("routes_" + name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False)
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        common(name)
