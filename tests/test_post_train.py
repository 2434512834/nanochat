import json
from functools import lru_cache
from dataclasses import asdict

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config
from nanochat.checkpoint_manager import build_model, load_model_from_dir, save_checkpoint
from nanochat.gpt import GPT
from scripts.post_train import encode, run


@pytest.fixture(scope="module", autouse=True)
def reuse_attention_probe():
    # Reuse the real isolated probe only for identical tiny-model configurations.
    from nanochat import gpt
    original = gpt.resolve_isolated_attention_backend
    cached = lru_cache(maxsize=8)(original)

    def probe(device, dtype, head_dim, heads, kv_heads, windows, requested, **kwargs):
        return cached(device, dtype, head_dim, heads, kv_heads, tuple(windows), requested, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gpt, "resolve_isolated_attention_backend", probe)
        yield


@pytest.mark.parametrize("kind", ["cpt", "kd", "dpo"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires CUDA BF16"))])
def test_stage(tmp_path, kind, monkeypatch, device):
    torch.manual_seed(5)
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    if device == "cuda":
        config.compute_dtype = "bfloat16"
    model = GPT(config)
    model.init_weights()
    src = tmp_path / "base" / "source"
    out = tmp_path / ("base_checkpoints" if kind == "cpt" else "chatsft_checkpoints") / kind
    save_checkpoint(src, 1, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tok)
    args = ["--source", str(src), "--source-step", "1", "--output", str(out),
            "--steps", "2", "--save-every", "1", "--device", device, "--max-bpb-increase", "1"]
    for split in ["train", "valid", "general"]:
        path = tmp_path / split
        row = dict(text=split[0] + "xxxxxxxxxx", prompt=split[0], teacher="tiny",
                   response="xxxx", chosen="xxxx", rejected="yyyy")
        path.write_text(json.dumps(row))
        args.extend(["--" + split, str(path)])
    run(kind, args)
    first, _, meta = build_model(out, 2, torch.device(device), "eval")
    assert meta["provenance"]["stage"] == kind
    assert meta["provenance"]["config"]["attention_backend"] == first.attention_backend
    assert meta["after"]["loss"] < meta["baseline"]["loss"]
    if kind == "cpt":
        _, _, loaded = load_model_from_dir(out.parent, torch.device(device), "train", model_tag=kind)
        assert loaded["optimizer_ranks"] == []
        assert loaded["checkpoint_id"] == meta["checkpoint_id"]
    if kind == "dpo":
        assert meta["baseline"]["reward_margin"] == 0.
        assert meta["after"]["reward_accuracy"] == 1.
        assert meta["baseline"]["loss"] == pytest.approx(0.693147)
    out.rename(out.with_name("first"))
    run(kind, args + ["--resume", "1"])
    second, _, _ = build_model(out, 2, torch.device(device), "eval")
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)
    if kind == "kd" and device == "cpu":
        out.rename(out.with_name("second"))
        with monkeypatch.context() as patch:
            results = iter([dict(loss=2., general_bpb=1.), dict(loss=1., general_bpb=3.)])
            patch.setattr("scripts.post_train.evaluate", lambda *args, **kwargs: next(results))
            with pytest.raises(ValueError, match="gate failed"):
                run(kind, args + ["--save-every", "0"])
        assert not out.exists()
        (tmp_path / "train").write_text((tmp_path / "train").read_text() + " ")
        with pytest.raises(ValueError, match="provenance mismatch"):
            run(kind, args + ["--resume", "1"])


def test_pair_and_mask():
    tok = make_tokenizer()
    with pytest.raises(ValueError, match="Identical"):
        encode(dict(prompt="Q", chosen="X", rejected="X "), "dpo", tok, 32)
    _, labels = encode(dict(prompt="Q", teacher="t", response="A"), "kd", tok, 32)[0]
    assert labels[:-2] == [-1] * (len(labels)-2)
    assert labels[-2:] == [65, tok.encode_special("<|assistant_end|>")]


def test_teacher_requires_complete_answer():
    from types import SimpleNamespace
    from scripts.kd_generate import generate

    tok = make_tokenizer()
    tokens = [65]
    teacher = SimpleNamespace(config=SimpleNamespace(sequence_len=32),
                              generate=lambda *args, **kwargs: iter(tokens))
    with pytest.raises(ValueError, match="unfinished"):
        generate(teacher, tok, "Q", 10)
    tokens.append(tok.encode_special("<|assistant_end|>"))
    assert generate(teacher, tok, "Q", 10) == "A"


def test_validation_weights_tokens_and_bytes(monkeypatch):
    from scripts.post_train import evaluate

    model = torch.nn.Identity()
    model.eval()
    monkeypatch.setattr("scripts.post_train.nll", lambda model, x: torch.tensor(x[0][0]))
    short = ([2], [1])
    long = ([9], [-1, 2, 3, 4])
    valid = [([short], None), ([long], None)]
    metrics = evaluate(model, valid, [(short, 3)], 0.1, domain_bytes=7)
    assert metrics["loss"] == pytest.approx(11 / 4)
    assert metrics["domain_bpb"] == pytest.approx(11 / (7 * 0.69314718))
    assert metrics["general_bpb"] == pytest.approx(2 / (3 * 0.69314718))
    assert not model.training
