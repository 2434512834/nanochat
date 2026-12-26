"""Reload the delivered copy experiment; no regex extraction or constrained decoding."""

import argparse
import json
from pathlib import Path

import torch
from lab import evaluate, generate, network


def load(root, device):
    m = json.loads((root / "metrics.json").read_text(encoding="utf8"))
    bank = (
        torch.load(root / "bank.pt", map_location="cpu", weights_only=True)
        if (root / "bank.pt").exists()
        else None
    )
    net = network(m["chars"], m["index"], m["dim"], m["layers"], device, bank)
    net.load_state_dict(
        torch.load(root / "model.pt", map_location=device, weights_only=True)
    )
    return net.eval(), m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "questions",
        nargs="*",
        default=["复制ABC给我", "复制ADC给我", "复制ADC给的我", "复制ABC123456给我"],
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--replay",
        type=Path,
        help="new directory for all independently regenerated answers",
    )
    args = p.parse_args()
    net, m = load(args.root, args.device)
    chars = m["chars"]
    missing = set("".join(args.questions)) - set(chars)
    if missing:
        p.error(f"Characters outside the toy vocabulary: {sorted(missing)}")
    for q, (answer, stop) in zip(
        args.questions, generate(net, args.questions, chars, m["limit"])
    ):
        print(
            json.dumps(
                {"prompt": q, "prediction": answer, "stopped": stop}, ensure_ascii=False
            )
        )
    if args.replay:
        args.replay.mkdir(parents=True, exist_ok=False)
        groups = {}
        # Preserve evaluation order and batch shapes from the A800.
        with (args.root / "predictions.jsonl").open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                groups.setdefault(r["group"], []).append((r["prompt"], r["answer"]))
        scores = evaluate(net, groups, chars, args.replay, m["limit"])
        meta = {
            "scores": scores,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        }
        (args.replay / "scores.json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        print(meta)
