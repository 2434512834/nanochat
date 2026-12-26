"""Schema validation, reference controls and corruption checks. No downloads."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from nanochat.quantization import artifact, validation
from nanochat.quantization.linear import convert
from nanochat.quantization.qwen import convert_qwen
from scripts.qwen_screen import screen
from test_quantization_native import model, C


@pytest.mark.parametrize(
    "kind,field,value",
    [("int4", "zeros", 16), ("e4m3", "codes", 127), ("e5m2", "codes", 124)],
)
@torch.no_grad()
def test_invalid_payload_even_with_matching_digest(tmp_path, kind, field, value):
    m, tok = model()
    c = replace(
        C, weight_dtype=kind, symmetric=kind != "int4", zero_point=kind == "int4"
    )
    info = convert(m, c)
    meta = dict(
        tokenizer=dict(
            sha256=hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
            versions=tok.get_encoding_versions(),
        ),
        checkpoint_id="a" * 64,
        checkpoint_manifest={"files": [dict(path="model_x", sha256="b" * 64)]},
    )
    root = tmp_path / "export"
    artifact.publish(root, m, tok, meta, c, info)
    artifact.load(root)
    index = json.loads((root / "index.json").read_bytes())
    entry = next(v for k, v in index.items() if k.endswith("." + field))
    weights = root / "packed_weights.bin"
    with weights.open("r+b") as f:
        f.seek(entry["offset"])
        f.write(bytes([value]))
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["files"][weights.name] = artifact.sha(weights)
    path.write_bytes(artifact.dump(manifest))
    with pytest.raises(ValueError, match="zero point|FP8 code"):
        artifact.load(root, expected=artifact.sha(path))


@pytest.mark.parametrize("bpb", [float("inf"), float("nan"), -1])
def test_pareto_invalid(bpb):
    with pytest.raises(ValueError):
        validation.pareto(
            [dict(split="development", bpb=bpb, bytes=5, peak=8, decode=1)]
        )


def test_zero_control_never_qualifies():
    p = json.loads(Path("configs/quantization/qwen_screen.json").read_text())
    base = dict(
        identity="v1",
        mode="bf16",
        valid=dict(bpb=1),
        test=dict(bpb=1),
        probes=dict(
            legacy_total=17, legacy=0, extra_total=500, independent=0, eos=1, repeat=0
        ),
    )
    candidate = dict(base, mode="fused", backends={"FUSED_DEQUANT_GEMM": 196})
    assert screen(base, candidate, [], [], p)["status"] == "FAIL"
    with pytest.raises(ValueError):
        screen(base, dict(candidate, identity="v2"), [], [], p)


def test_qwen_adapter_preserves_ties_and_rejects_shared_projections(monkeypatch):
    from torch import nn

    m = nn.Module()
    m.config = SimpleNamespace(model_type="qwen3", num_hidden_layers=1)
    m.model = nn.Module()
    b = nn.Module()
    b.self_attn = nn.Module()
    b.mlp = nn.Module()
    m.model.layers = nn.ModuleList([b])
    m.model.embed_tokens = nn.Embedding(32, 32)
    m.lm_head = nn.Linear(32, 32, bias=False)
    m.lm_head.weight = m.model.embed_tokens.weight
    for mod, projections in [
        (b.self_attn, ("q", "k", "v", "o")),
        (b.mlp, ("gate", "up", "down")),
    ]:
        for name in projections:
            setattr(mod, name + "_proj", nn.Linear(32, 32, bias=False))
    m.bfloat16().eval()
    saved = b.mlp.down_proj.weight
    b.mlp.down_proj.weight = b.mlp.up_proj.weight
    with pytest.raises(ValueError, match="shared"):
        convert_qwen(m, "w4")
    assert isinstance(b.self_attn.q_proj, nn.Linear)
    b.mlp.down_proj.weight = saved
    from nanochat.quantization import qwen

    monkeypatch.setattr(
        qwen,
        "_projection_inputs",
        lambda model, tokens: {
            name: torch.ones(2, 32) for name in qwen.projection_names(model.config)
        },
    )
    with pytest.raises(ValueError, match="threshold"):
        convert_qwen(m, "w4", max_error=float("nan"))
    protected = convert_qwen(m, "w4", calibration=torch.tensor([[1]]), max_error=0)
    assert all(row["retained_bf16"] for row in protected.values())
    assert b.mlp.down_proj.weight is saved
    stats = convert_qwen(m, "w4")
    assert len(stats) == 7 and m.lm_head.weight is m.model.embed_tokens.weight
    assert not list(b.parameters())
    assert torch.isfinite(
        b.mlp.down_proj(torch.ones(1, 32, dtype=torch.bfloat16))
    ).all()


def test_snapshot_checksum_before_loading(tmp_path):
    from nanochat.quantization.qwen_snapshot import load

    path = tmp_path / "manifest.json"
    path.write_bytes(
        artifact.dump(
            dict(
                schema="qwen3-rtn-v1",
                mode="w4",
                group=32,
                files={"packed.safetensors": "0" * 64},
            )
        )
    )
    with pytest.raises(ValueError, match="Untrusted"):
        load(tmp_path, "a" * 64)
    (tmp_path / "packed.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path, artifact.sha(path))


def test_kdconv_corpus(tmp_path):
    from scripts.qwen_corpus import build

    for split in ("train", "dev", "test"):
        dialogs = [
            {"messages": [{"message": x}]}
            for x in [
                "  ",
                "１２ ３" if split == "train" else "12   3",
                *(split + str(i) for i in range(32)),
            ]
        ]
        (tmp_path / (split + ".json")).write_text(json.dumps(dialogs))
    build(tmp_path, tmp_path)
    data = json.loads((tmp_path / "corpus.json").read_text())
    assert len(set().union(*data.values())) == 96
    assert "12   3" not in data["valid"].values()
    with pytest.raises(FileExistsError):
        build(tmp_path, tmp_path)


def test_stable_trials_independent_goals():
    p = json.loads(Path("configs/quantization/qwen_screen.json").read_text())
    base = dict(
        mode="bf16",
        identity="same",
        valid=dict(bpb=1),
        test=dict(bpb=1),
        probes=dict(
            legacy=17,
            legacy_total=17,
            independent=300,
            extra_total=300,
            eos=1,
            repeat=0,
        ),
    )
    other = dict(base, mode="fused", backends={"FUSED_DEQUANT_GEMM": 196})
    r = dict(
        batch=1,
        length=128,
        steps=128,
        warmup=100,
        decode=20,
        prefill=100,
        seconds=[0.05] * 128,
        decode_memory={"peak": 1000},
        prefill_memory={"peak": 1000},
    )
    runs = [r] * 10
    fast = screen(base, other, runs, [dict(r, decode=24)] * 10, p)
    assert fast["speed"] and not fast["memory"] and fast["status"] == "PARTIAL"
    with pytest.raises(ValueError, match="timing"):
        screen(base, other, runs, [dict(r, prefill=float("nan"))] * 10, p)
    with pytest.raises(ValueError, match="count"):
        screen(base, dict(other, probes=dict(base["probes"], legacy=18)), [], [], p)


def test_objective_trial_requires_paired_questions(tmp_path):
    from scripts.qwen_screen import objective_gate

    path = tmp_path / "main" / "raw"
    path.mkdir(parents=True)
    baseline = dict(
        mode="bf16",
        identity="same",
        group=32,
        backends={},
        torch="same",
        device="same",
        prepare_decode=False,
    )
    candidate = dict(
        baseline,
        mode="native",
        prepare_decode=True,
        backends={"NATIVE_LOW_PRECISION": 1},
    )
    for row in (baseline, candidate):
        row["objective"] = dict(
            total=1,
            normal_end=1,
            correct=1,
            rows=[dict(prompt="same", expected="yes", correct=True)],
        )
        (path / (row["mode"] + ".json")).write_text(json.dumps(row))
    p = json.loads(Path("configs/quantization/qwen_screen.json").read_text())
    assert not objective_gate(tmp_path, baseline, candidate, p)["sufficient"]
    candidate["objective"]["rows"][0]["prompt"] = "different"
    (path / "native.json").write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="Unpaired"):
        objective_gate(tmp_path, baseline, candidate, p)
