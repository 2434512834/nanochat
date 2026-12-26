"""Compare entire replay weights to archived steps and count sampled response tokens."""

import random
from runner import O, Z, json, load, torch
from nanochat.training_routes.encoding import encode_row
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.model_config import bind_model_config
from runner import build_model, DEVICE, resolve_precision_policy


def verify():
    result = {}
    m, t = load()
    del m
    for n, key, step, source in [
        (1, "original", 800, "compact"),
        (2, "full", 3000, "sft"),
    ]:
        a, b = [
            build_model(
                root, step, torch.device("cpu"), "eval", attention_backend="sdpa"
            )[0].state_dict()
            for root in (Z / f"sft{n}", O.parent / f"replay_{key}")
        ]
        assert set(a) == set(b)
        rows = []
        for l in (Z / f"dataset/{source}/train.jsonl").open():
            (((x, y),),) = encode_row(json.loads(l), "distill", t, 4096)
            rows.append((len(x), sum(i != -100 for i in y)))
        rng = random.Random(42)
        seq = [rng.choice(rows) for _ in range(step * 2)]
        result[key] = dict(
            tensors=len(a),
            equal=sum(torch.equal(a[k], b[k]) for k in a),
            max_abs=max(float((a[k].float() - b[k].float()).abs().max()) for k in a),
            inputs=sum(x for x, y in seq),
            supervised=sum(y for x, y in seq),
            at_most_128=sum(x <= 128 for x, y in seq),
            rows=len(seq),
        )
    print(result)
    (O / "reproduce.json").write_text(json.dumps(result))


def export():
    m, t = load("coverage")
    dest = O / "checkpoints/coverage"
    save_checkpoint(
        dest,
        960,
        m.state_dict(),
        None,
        {
            **bind_model_config(m.config),
            "step": 960,
            "experiment": "coverage",
            "previous_steps": 2280,
            "purpose": "diagnostic-only",
        },
        tokenizer=t,
    )
    mm, t, _ = build_model(
        dest,
        960,
        DEVICE,
        "eval",
        attention_backend="sdpa",
        precision_policy=resolve_precision_policy(DEVICE, "float32"),
    )
    assert all(torch.equal(p, mm.state_dict()[k]) for k, p in m.state_dict().items())


if __name__ == "__main__":
    verify()
    if (O / "coverage.pt").exists():
        export()
