"""Width policy, trainable projections, independent math reference and card launch plans."""
import json
from pathlib import Path

import pytest
import torch

from nanochat.ffn import resolve_ffn_width
from nanochat.gpt import GPT, GPTConfig, MLP
from nanochat.model_config import bind_model_config, parse_model_config
from scripts import launch_text
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("width,expected", [(384, 1152), (512, 1536), (768, 2176),
                                            (1536, 4352), (2048, 5760)])
def test_default_width(width, expected):
    args = base_parser().parse_args(["--depth=4", f"--aspect-ratio={width//4}",
                                     "--head-dim=32"])
    model = preview_model(args, 256, "float32")
    assert model.config.ffn_activation == "swiglu"
    assert model.config.ffn_hidden_dim == expected
    assert GPTConfig(n_embd=width, ffn_activation="swiglu").ffn_hidden_dim == expected
    for activation in ("relu2", "situ", "gelu"):
        assert resolve_ffn_width(width, activation) == expected
    assert resolve_ffn_width(width, "swiglu", hidden=384) == 384
    assert sum(p.numel() for p in model.transformer.h[0].mlp.parameters()) == 3*width*expected
    args.ffn_activation = "relu2"
    baseline = preview_model(args, 256, "float32")
    delta = expected * width * 4
    assert model.num_matmul_params()-baseline.num_matmul_params() == delta
    assert model.estimate_flops()-baseline.estimate_flops() == 6*delta


@pytest.mark.parametrize("activation", ["swiglu", "relu2", "situ", "gelu"])
@pytest.mark.parametrize("expansion,dense_width,latent_width", [
    (None, 1152, 640), (3, 1152, 640), (3.5, 1408, 768), (4, 1536, 768),
])
def test_expansion_shared_by_dense_routed_and_shared_ffns(activation, expansion, dense_width, latent_width):
    flags = ["--depth=2", "--aspect-ratio=192", "--head-dim=96", "--attention=mha",
             "--moe", "--experts=4", "--first-dense-layers=1", "--expert-latent-dim=192",
             "--shared-expert", f"--ffn-activation={activation}"]
    if expansion is not None:
        flags.append(f"--ffn-expansion={expansion}")
    model = preview_model(base_parser().parse_args(flags), 256, "float32")
    dense, routed = [block.mlp for block in model.transformer.h]
    assert dense.c_fc.out_features == routed.shared.c_fc.out_features == dense_width
    assert all(expert.c_fc.out_features == latent_width for expert in routed.experts)


@pytest.mark.parametrize("options", [dict(align=0), dict(hidden=-1), dict(hidden=True),
    dict(expansion=0), dict(expansion=float("nan")), dict(expansion=float("inf")),
    dict(expansion="8/0"), dict(expansion="1e100000000"),
    dict(align=128, hidden=129), dict(expansion=2, hidden=128)])
def test_bad_width(options):
    with pytest.raises(ValueError):
        resolve_ffn_width(768, "swiglu", **options)


def test_fresh_latent_expert_and_old_null_widths():
    cfg = GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=384, ffn_activation="swiglu",
                    experts=4, expert_latent_dim=192, shared_expert=True)
    assert (cfg.ffn_hidden_dim, cfg.expert_hidden_dim) == (1152, 640)
    with torch.device("meta"):
        layer = GPT(cfg).transformer.h[0].mlp
    assert layer.experts[0].c_gate.weight.shape == (640, 192)
    assert layer.shared.c_gate.weight.shape == (1152, 384)
    # The latent projections and shared FFN remain active, only unselected experts drop out.
    with torch.device("meta"):
        model = GPT(cfg)
    total_linear = sum(p.in_features * p.out_features for p in model.modules()
                       if isinstance(p, torch.nn.Linear))
    inactive = cfg.n_layer * (cfg.experts - cfg.expert_top_k) * 3 * 640 * 192
    assert model.num_matmul_params() == total_linear - inactive
    old = GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=384, ffn_activation="swiglu",
                    experts=4, expert_latent_dim=192, ffn_hidden_dim=None, expert_hidden_dim=None)
    doc = bind_model_config(old)
    restored = parse_model_config(doc, require_digest=True)
    assert bind_model_config(restored) == doc
    with torch.device("meta"):
        layer = GPT(restored).transformer.h[0].mlp
    assert layer.experts[0].c_gate.weight.shape == (768, 192)
    assert restored.ffn_hidden_dim is None
    doc["model_config"]["ffn_hidden_dim"] = 1024
    with pytest.raises(ValueError, match="SHA-256"):
        parse_model_config(doc, require_digest=True)


@pytest.mark.parametrize("family", ["a100", "a800", "3090", "rtx"])
def test_card_plan(family, capsys):
    for flags, expected in [(["--ffn-expansion=5/2", "--ffn-align=64"], None),
                            (["--ffn-hidden-dim=1024"], 1024)]:
        launch_text.main([family, "--plan", "--no-teacher", "--ffn-activation=swiglu", *flags])
        base = json.loads(capsys.readouterr().out)["stages"][1]["args"]
        assert sum(a.startswith("--ffn-activation=") for a in base) == 1
        cfg = preview_model(base_parser().parse_args(base), 256, "float32").config
        assert cfg.ffn_activation == "swiglu"
        assert cfg.ffn_hidden_dim == (expected or cfg.n_embd*5//2)


def test_reasoning_yaml_width(tmp_path):
    import yaml
    from scripts.reasoning_run import read_config
    values = yaml.safe_load(Path("runs/reasoning_smoke.yaml").read_bytes())
    path = tmp_path / "reasoning.yaml"
    values["ffn_expansion"] = "8/3"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="mutually exclusive"):
        read_config(path)
    del values["ffn_hidden_dim"]
    values.update(depth=6, aspect_ratio=128)
    path.write_text(yaml.safe_dump(values))
    assert read_config(path).ffn_hidden_dim == 2048


@pytest.mark.parametrize("requested", [None, "auto", "fa2", "fa3"])
def test_4060_yaml_reader(tmp_path, requested):
    import subprocess
    import sys
    import yaml
    source = Path("runs/4060.sh").read_text(encoding="utf8")
    reader = source[source.index("import yaml"):].split("\nPY\n", 1)[0]
    config = yaml.safe_load(Path("runs/4060.yaml").read_bytes())
    assert config["model"].pop("attention_backend") == "sdpa"
    if requested is not None:
        config["model"]["attention_backend"] = requested
    config["model"].update(ffn_activation="swiglu", ffn_align=64, ffn_expansion="8/3")
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(config))
    result = subprocess.check_output([sys.executable, "-c", "import sys\nfrom pathlib import Path\n"+reader,
                                      str(path)], text=True)
    assert result.splitlines()[11] == (requested or "sdpa")
    assert result.splitlines()[19:] == ["--ffn-expansion=8/3", "--ffn-align=64"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,limit", [(torch.float32, 3e-6), (torch.bfloat16, .02)])
def test_swiglu_against_cpu_double(device, dtype, limit):
    torch.manual_seed(312)
    layer = MLP(GPTConfig(n_embd=64, ffn_activation="swiglu", ffn_hidden_dim=192)).to(device)
    x = torch.randn(2, 16, 64).to(device, dtype).requires_grad_()
    dy = torch.randn_like(x)
    leaves = (x, layer.c_gate.weight, layer.c_fc.weight, layer.c_proj.weight)
    refs = [t.detach().cpu().double().requires_grad_() for t in leaves]
    a, gate, up, down = refs
    z = a @ gate.T
    expected = (z * torch.sigmoid(z) * (a @ up.T)) @ down.T
    actual = layer(x)
    gradients = torch.autograd.grad(actual, leaves, dy)
    oracle = torch.autograd.grad(expected, refs, dy.cpu().double())
    for result, target in zip((actual, *gradients), (expected, *oracle), strict=True):
        assert torch.isfinite(result).all() and target.norm() > 0
        assert (result.detach().cpu().double()-target).norm() / target.norm() < limit


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("experts", [0, 2])
def test_gate_up_down_update(device, experts):
    torch.manual_seed(21)
    model = GPT(GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=64, sequence_len=32,
                          ffn_activation="swiglu", vocab_size=128, experts=experts,
                          shared_expert=bool(experts), compute_dtype="float32")).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    opt = model.setup_optimizer()
    matrices = {n:p for n,p in model.named_parameters() if ".mlp." in n and
                n.endswith(("c_gate.weight", "c_fc.weight", "c_proj.weight"))}
    assert len(matrices) == 6 * (experts+1)
    slots = [id(p) for g in opt.param_groups if g["kind"] == "muon" for p in g["params"]]
    assert all(slots.count(id(p)) == 1 for p in matrices.values())
    for i in range(3):
        x = torch.randint(128, (4,32), device=device)
        opt.zero_grad(set_to_none=True)
        loss = model(x, x.roll(-1, 1))
        assert loss.isfinite()
        loss.backward()
        before = {n:p.detach().clone() for n,p in matrices.items()}
        for n,p in matrices.items():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            if i == 0 and "c_proj" in n:
                assert not p.count_nonzero()
            if i == 0 and "c_proj" not in n:
                assert p.abs().max() <= .4 * (3 / 64) ** .5
                assert not p.grad.count_nonzero()
            if i == 2:
                assert 0 < p.grad.norm() < torch.inf
        opt.step()
    assert all(torch.isfinite(p).all() and not torch.equal(before[n],p) for n,p in matrices.items())
