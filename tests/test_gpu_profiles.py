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
def test_hardware_policy(monkeypatch, name, key, sm, batch, backend, fp8):
    profile = detect.resolve("auto", name, sm)
    assert profile.name == key and profile.fp8 is fp8
    assert detect.resolve(key, name, sm) == profile
    assert base_parser().parse_args(["--gpu-model", key.upper()]).gpu_model == key
    assert memory.select_microbatch(profile, 32768, 1024, 1, 32) == batch
    assert memory.select_microbatch(profile, 3072, 1024, 1, 32) == 1
    monkeypatch.setattr(attention, "find_spec", lambda _: True)
    cfg = GPTConfig()
    def pick(independent=False, requested=None):
        return attention.choose(profile, requested, cfg, torch.bfloat16, independent, "full")
    assert pick() == ("sdpa" if key == "5090" else "fa2")
    assert pick(True) == ("sdpa" if key == "5090" else "fa2")
    assert pick(requested="auto") == backend
    assert pick(requested="sdpa") == "sdpa"
    monkeypatch.setattr(attention, "find_spec", lambda _: None)
    assert pick() == ("sdpa" if key == "5090" else "fa2")
    assert pick(requested="auto") == "sdpa"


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


def test_ampere_profiles_share_operator_policy_but_keep_device_identity():
    a100 = detect.lookup("a100")
    a800 = detect.lookup("a800")
    assert a100.name == "a100" and a800.name == "a800"
    assert a100.optimizations is a800.optimizations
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
def test_profile_graph_and_gradients():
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
                    expert_hidden_dim=128)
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
