"""One fresh evaluation after all model choices, with no further training."""

from runner import (
    O,
    DEVICE,
    build_model,
    resolve_precision_policy,
    encode,
    assess,
    json,
)
from transfer import universe, labels, render
from coverage_train import augmented


def evaluate():
    result = {}
    for dtype in ("float32", "bfloat16"):
        m, t, _ = build_model(
            O / "checkpoints/coverage",
            960,
            DEVICE,
            "eval",
            attention_backend="sdpa",
            precision_policy=resolve_precision_policy(DEVICE, dtype),
        )
        keys = {tuple(r[2]) for r in augmented(t)["train"]}
        samples = {}
        for task in labels:
            vals = universe(task)[4000:4256]
            samples[task] = [render(task, s) for s in vals]
            samples[task + "_template"] = [render(task, s, 1) for s in vals]
            if task == "copy":
                samples["no_colon"] = [("请复制" + s, s) for s in vals]
                samples["len4"] = [render("copy", s + "6") for s in vals]
                samples["len8"] = [render("copy", s + "1" + s + "2") for s in vals]
        scores = result[dtype] = {}
        for key, v in samples.items():
            r = [encode(t, x) for x in v]
            assert len(r) == 256 and not keys.intersection(tuple(row[2]) for row in r)
            scores[key] = assess(m, t, r, detail=True)
            print(dtype, key, scores[key]["correct"], flush=True)
        (O / "heldout.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
