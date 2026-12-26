"""Compare JSONL parsing and tiny CPT steps with identical raw bytes and model state."""

import contextlib
import hashlib
import io
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
from test_checkpoint_manager import make_tokenizer, small_config

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes import admission
from scripts import post_train, stage_train


def uncached(raw):
    return json.loads(
        raw,
        object_pairs_hook=admission._unique_object,
        parse_float=admission._finite_float,
        parse_constant=admission._finite_float,
    )


def measure(root, device):
    decoders = {"old": uncached, "cached": admission.parse_training_json}
    for label, text in (("ascii", "train example "), ("utf8", "中文训练文本")):
        path = root / label
        path.write_bytes(
            b"".join(
                (
                    json.dumps({"text": f"{text}{i:06d}"}, ensure_ascii=False) + "\n"
                ).encode()
                for i in range(12000)
            )
        )
        times = {name: [] for name in decoders}
        for i in range(22):
            pair = []
            for name in list(decoders) if i % 2 else list(reversed(decoders)):
                hashes = {}
                with patch.object(admission, "parse_training_json", decoders[name]):
                    begin = time.perf_counter()
                    rows = post_train.read_rows(path, hashes)
                    elapsed = time.perf_counter() - begin
                if i >= 2:
                    times[name].append(12000 / elapsed)
                pair.append((rows, hashes))
            assert pair[0] == pair[1] and len(rows) == 12000
        print(json.dumps({"work": label, "records_per_second": times}), flush=True)

    torch.manual_seed(5)
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    config.compute_dtype = "float32"
    with contextlib.redirect_stdout(io.StringIO()):
        model = GPT(config)
    model.init_weights()
    save_checkpoint(
        root / "source",
        1,
        model.state_dict(),
        None,
        bind_model_config(config),
        tokenizer=tok,
    )
    (root / "train").write_bytes(
        b"".join((root / "ascii").read_bytes().splitlines(True)[:128])
    )
    (root / "val").write_text('{"text":"independent holdout"}')
    elapsed = {name: [] for name in decoders}

    def tick():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    for i in range(12):
        pair = []
        for name in list(decoders) if i % 2 else list(reversed(decoders)):
            torch.manual_seed(712)
            out = root / f"{i}-{name}"
            argv = [
                "cpt_train",
                "--source-dir",
                str(root / "source"),
                "--source-step",
                "1",
                "--train",
                str(root / "train"),
                "--validation",
                str(root / "val"),
                "--steps",
                "4",
                "--device",
                device,
                "--output-dir",
                str(out),
                "--accumulation-steps",
                "2",
                "--attention-backend",
                "sdpa",
                "--cuda-graph",
                "off",
                "--compute-dtype",
                "float32",
            ]
            with (
                patch.object(admission, "parse_training_json", decoders[name]),
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                begin = tick()
                stage_train.main("cpt")
                seconds = tick() - begin
                restored, _, meta = build_model(out, 4, torch.device("cpu"), "eval")
            if i >= 2:
                elapsed[name].append(seconds)
            digest = hashlib.sha256()
            for tensor in restored.state_dict().values():
                digest.update(
                    tensor.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                )
            pair.append(
                (
                    digest.hexdigest(),
                    meta["stage_training"]["after"]["validation"]["loss"],
                )
            )
        assert pair[0] == pair[1]
    print(
        json.dumps(
            {
                "work": device,
                "seconds": elapsed,
                "weight_and_loss": pair[0],
                "median": {
                    key: statistics.median(values) for key, values in elapsed.items()
                },
            }
        )
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        measure(Path(folder), sys.argv[1])
