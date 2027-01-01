import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import attention, detect, memory, runtime
from scripts.training_cli import base_parser, sft_parser


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_capture_stream_outlives_graph_without_retaining_model():
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from nanochat.gpu_profiles.graph import GraphedTrainStep

    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((), device="cuda"))

        def forward(self, x, y, loss_reduction):
            return (self.weight * x - y).square().sum()

    step = GraphedTrainStep(Scalar(), {})
    x = torch.ones(4, device="cuda")
    for _ in range(5):
        step.model.zero_grad(set_to_none=True)
        step(x, x + 1, 4)
    torch.cuda.synchronize()
    assert step.replays == 2
    stream = step.stream
    old = [weakref.ref(obj) for obj in (step, step.graph, step.model, step.x, step.y, step.total)]
    del step
    gc.collect()
    assert all(ref() is None for ref in old)
    assert GraphedTrainStep(Scalar(), {}).stream is stream
    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(lambda: GraphedTrainStep(Scalar(), {}).stream).result()
    assert other.cuda_stream != stream.cuda_stream


@pytest.mark.parametrize("name,key,sm,batch,backend,fp8", [
    ("NVIDIA GeForce RTX 4060 Ti", "4060", (8, 9), 4, "fa2", True),
    ("NVIDIA GeForce RTX 3090", "3090", (8, 6), 4, "fa2", False),
    ("NVIDIA GeForce RTX 4090", "4090", (8, 9), 8, "fa2", True),
    ("NVIDIA GeForce RTX 5090", "5090", (12, 0), 8, "sdpa", True),
    ("NVIDIA A100-SXM4-80GB", "a100", (8, 0), 16, "fa2", False),
    ("NVIDIA A800 80GB PCIe", "a800", (8, 0), 16, "fa2", False),
    ("NVIDIA H100 80GB HBM3", "h100", (9, 0), 16, "fa3", True),
])
def test_hardware_policy(name, key, sm, batch, backend, fp8):
    profile = detect.resolve("auto", name, sm)
    expected_name = "a100a800" if key in ("a100", "a800") else key
    assert profile.name == expected_name and profile.fp8 is fp8 and profile.attention == backend
    assert detect.resolve(key, name, sm) == profile
    assert base_parser().parse_args(["--gpu-model", key.upper()]).gpu_model == key
    assert memory.select_microbatch(profile, 32768, 1024, 1, 32) == batch
    assert memory.select_microbatch(profile, 3072, 1024, 1, 32) == 1
    cfg = GPTConfig()
    advisory = "sdpa" if backend == "sdpa" else "auto"
    assert attention.choose(profile, None, cfg, torch.bfloat16) == advisory
    assert attention.choose(profile, "auto", cfg, torch.bfloat16) == "auto"
    assert attention.choose(profile, "sdpa", cfg, torch.bfloat16) == "sdpa"
    assert attention.choose(profile, "fa2", cfg, torch.bfloat16) == "fa2"
    assert attention.choose(profile, "auto", cfg, torch.float32) == "auto"


def test_selection_guards():
    assert not base_parser().parse_args([]).compile_graph_model
    assert base_parser().parse_args(["--compile-graph-model"]).compile_graph_model
    assert not hasattr(sft_parser().parse_args([]), "compile_graph_model")
    assert sft_parser().parse_args(["--gpu-model=Ｈ１００"]).gpu_model == "h100"
    assert base_parser().parse_args(["--gpu-model=RTX 4060 Ti"]).gpu_model == "4060"
    assert detect.resolve("auto", "cpu", ()) is None
    assert detect.resolve("auto", "NVIDIA A1000", (8, 6)) is None
    with pytest.raises(ValueError, match="does not match"):
        detect.resolve("4090", "NVIDIA GeForce RTX 4060", (8, 9))
    with pytest.raises(ValueError, match="expected SM"):
        detect.resolve("auto", "NVIDIA H100", (8, 0))


def test_ampere_devices_share_one_sm80_profile():
    a100 = detect.lookup("a100")
    a800 = detect.lookup("a800")
    assert a100 is a800
    assert a100.name == "a100a800"
    assert (a100.sm, a100.microbatch, a100.attention, a100.fp8, a100.tiles) == (
        a800.sm, a800.microbatch, a800.attention, a800.fp8, a800.tiles)
    with pytest.raises(ValueError, match="does not match"):
        detect.resolve("a100", "NVIDIA A800 80GB", (8, 0))


def test_no_cuda_and_explicit_options():
    m = GPT(GPTConfig(n_layer=1, n_embd=64, n_head=1, n_kv_head=1, vocab_size=128))
    args = base_parser().parse_args(["--fused-ce=off", "--cuda-graph=off"])
    report = runtime.configure(m, args, torch.device("cpu"), False, None)
    assert not report["graph"] and not report["compile_projection"] and not report["fused_ce"]
    args.compile_projection = "on"
    with pytest.raises(ValueError, match="compile-projection"):
        runtime.configure(m, args, torch.device("cpu"), False, None)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="needs BF16 CUDA")
@pytest.mark.parametrize("learned_rms_norm", [False, True])
def test_profile_graph_and_gradients(learned_rms_norm):
    from nanochat.attention.fa2_train import GraphedTrainStep
    from nanochat.training_routes.experts import finish_routing
    parser = base_parser()
    # This exercises the graph kernels, including on SM80 where the production
    # profile intentionally keeps graph capture and compilation disabled.
    args = parser.parse_args(["--device-batch-size=2", "--cuda-graph=on",
                              "--compile-projection=on", "--compile-rmsnorm=on"])
    device = torch.device("cuda")
    profile = detect.select(args, device, parser)
    if profile is None:
        pytest.skip("unlisted GPU")
    cfg = GPTConfig(sequence_len=128, vocab_size=512, n_layer=1, n_embd=128, n_head=2,
                    n_kv_head=1, compute_dtype="bfloat16", experts=4, expert_top_k=2,
                    expert_hidden_dim=128, learned_rms_norm=learned_rms_norm)
    torch.manual_seed(734)
    ref, opt = GPT(cfg).cuda(), GPT(cfg).cuda()
    for model in (ref, opt):
        model.init_weights()
        model.configure_attention_backend("cuda", "sdpa")
        model.transformer.h[0].mlp.monitor = True
    for name, param in ref.named_parameters():
        if name.endswith("c_proj.weight"):
            torch.nn.init.normal_(param, std=.02)
    opt.load_state_dict(ref.state_dict())
    before = torch.cuda.get_rng_state()
    report = runtime.configure(opt, args, device, False, profile)
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert report["graph"] and report["compile_projection"] and report["compile_rmsnorm"]
    assert report["grouped"] == report["fused"] == 1 and report["gemm"]
    assert set(ref.state_dict()) == set(opt.state_dict())
    step = GraphedTrainStep(opt, {})
    for i in range(6):
        x = torch.randint(512, (2, 128), device=device)
        for model in (ref, opt):
            model.zero_grad(set_to_none=True)
        loss = ref(x, x, loss_reduction="sum")
        (loss / 256).backward()
        actual = step(x, x, 256)
        torch.testing.assert_close(actual / 256, loss.detach() / 256, rtol=.001, atol=.001)
        for p, q in zip(ref.parameters(), opt.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=.04, atol=.0005)
        for model in (ref, opt):
            assert model.transformer.h[0].mlp.pending_counts.sum().item() == 512
            finish_routing(model)
    assert step.replays == 3 and not step.fallbacks


@pytest.mark.parametrize("name", ["NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 4060 Ti"])
@pytest.mark.parametrize("parser", [base_parser, sft_parser])
def test_fresh_4060_training_defaults_to_sdpa_without_changing_explicit_requests(name, parser):
    profile = detect.resolve("auto", name, (8, 9))
    other = detect.resolve("auto", "NVIDIA GeForce RTX 4090", (8, 9))
    omitted = parser().parse_args([]).attention_backend
    assert omitted is None
    assert attention.training_default(profile, omitted, resuming=False) == "sdpa"
    assert attention.training_default(profile, omitted, resuming=True) is None
    assert attention.training_default(other, omitted, resuming=False) is None
    for backend in ("auto", "fa2", "fa3", "sdpa"):
        requested = parser().parse_args(["--attention-backend", backend]).attention_backend
        assert attention.training_default(profile, requested, resuming=False) == backend
        assert attention.training_default(profile, requested, resuming=True) == backend


def test_4060_sft_resume_still_uses_the_saved_fa2_backend(tmp_path, monkeypatch):
    from nanochat.chat_protocol import SFT_RESUME_VERSION, chat_protocol_record, chat_resume_binding
    from nanochat.checkpoint_manager import build_model, save_checkpoint, tokenizer_sha256
    from nanochat.model_config import bind_model_config
    from tokenizer_test_helpers import make_tokenizer

    tokenizer = make_tokenizer()
    config = GPTConfig(n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       sequence_len=16, vocab_size=tokenizer.get_vocab_size(), compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    metadata = {**bind_model_config(config), "chat_protocol": chat_protocol_record(),
                "sft_resume": {"format_version": SFT_RESUME_VERSION,
                               "chat_binding": chat_resume_binding(tokenizer_sha256(tokenizer)),
                               "config": {"actual_attention_backend": "fa2", "isolate_conversations": 1}}}
    save_checkpoint(tmp_path, 1, model.state_dict(), None, metadata, tokenizer=tokenizer)

    calls = []

    def observe(model, device, backend, *, packed=False):
        calls.append((backend, packed))
        return backend

    monkeypatch.delenv("NANOCHAT_TRAIN_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(GPT, "configure_attention_backend", observe)
    profile = detect.resolve("auto", "NVIDIA GeForce RTX 4060 Ti", (8, 9))
    for resuming, cli in ((False, []), (True, ["--resume-step=1"]), (True, ["--resume-step=1", "--attention-backend=auto"])):
        parsed = sft_parser().parse_args(cli)
        requested = attention.training_default(profile, parsed.attention_backend, resuming=resuming)
        build_model(tmp_path, 1, torch.device("cpu"), "train", attention_backend=requested,
                    preserve_sft_backend=resuming, **attention.stage_selector(profile, requested))
    assert calls == [("sdpa", False), ("fa2", True), ("fa2", True)]


def test_native_cpt_uses_and_checkpoints_implicit_4060_backend(tmp_path, monkeypatch):
    import json
    import sys

    from nanochat.checkpoint_manager import build_model, save_checkpoint
    from nanochat.model_config import bind_model_config
    from scripts import stage_train
    from tokenizer_test_helpers import make_tokenizer

    tokenizer = make_tokenizer()
    config = GPTConfig(n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       sequence_len=16, vocab_size=tokenizer.get_vocab_size())
    parent = GPT(config)
    parent.init_weights()
    source = tmp_path / "parent"
    save_checkpoint(source, 1, parent.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    train, validation, output = (tmp_path / name for name in ("train.jsonl", "val.jsonl", "output"))
    train.write_text('{"text":"training text"}\n', encoding="utf-8")
    validation.write_text('{"text":"held out"}\n', encoding="utf-8")
    profile = detect.resolve("auto", "NVIDIA GeForce RTX 4060 Ti", (8, 9))
    monkeypatch.setattr(detect, "select", lambda *args: profile)
    monkeypatch.delenv("NANOCHAT_TRAIN_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(sys, "argv", ["cpt", "--device=cpu", "--steps=1", "--source-step=1",
                                     "--source-dir", str(source), "--output-dir", str(output),
                                     "--train", str(train), "--validation", str(validation)])
    stage_train.main("cpt")
    metadata = json.loads((output / "meta_000001.json").read_bytes())
    assert metadata["stage_resume"]["contract"]["attention"] == {
        "requested": "sdpa", "policy": "sdpa", "reference": None, "extra_teachers": [],
    }
    assert "attention_backend" not in metadata["stage_training"]["settings"]
    model, _, _ = build_model(
        output, 1, torch.device("cpu"), "train", preserve_stage_backend=True,
        attention_selector=lambda *_: pytest.fail("resume must select the recorded backend"),
    )
    assert model.attention_backend == "sdpa"
