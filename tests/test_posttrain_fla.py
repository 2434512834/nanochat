from copy import deepcopy
from dataclasses import replace
import sys

import pytest
import torch

from nanochat.attention.fla_train import configure_posttrain_backend
from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.generation.cache import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.fixture
def cuda_fla():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires CUDA with native BF16")
    pytest.importorskip("fla")


def test_posttrain_fla_rejects_unsupported_device_and_resume_override():
    model = GPT(GPTConfig(attention_variant="gdn", n_layer=1, n_head=1, n_kv_head=1, n_embd=32))
    with pytest.raises(ValueError, match="requires CUDA with native BF16"):
        configure_posttrain_backend(model, "fla")
    with pytest.raises(ValueError, match="conflicts with the checkpoint"):
        configure_posttrain_backend(model, "fla", saved={})


@pytest.mark.parametrize(("arch", "kernel"), (("gdn", "chunk_gated_delta_rule"), ("kda", "chunk_kda")))
def test_posttrain_fla_packed_parity_and_actual_cuda_kernel(cuda_fla, arch, kernel):
    torch.manual_seed(71)
    cfg = GPTConfig(attention_variant=arch, n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
                    sequence_len=64, vocab_size=128, compute_dtype="bfloat16")
    standard = GPT(cfg).cuda()
    standard.init_weights()
    standard.configure_attention_backend("cuda", "sdpa")
    for block in standard.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    candidate = deepcopy(standard)
    assert configure_posttrain_backend(candidate, "fla") == "fla"
    ids = torch.randint(cfg.vocab_size, (2, 64), device="cuda")
    labels = torch.roll(ids, -1, dims=1)
    second_doc = torch.arange(64, device="cuda")[None] >= torch.tensor([[21], [37]], device="cuda")
    docs = second_doc.long()

    def run(model):
        loss = model(ids, labels, document_ids=docs)
        loss.backward()
        return loss

    expected = run(standard)
    run(candidate)  # Warm up both the forward and backward kernels before profiling.
    candidate.zero_grad(set_to_none=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        actual = run(candidate)
    assert any(event.device_type == torch.autograd.DeviceType.CUDA
               and kernel in event.name.lower() for event in prof.events())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.015)
    for base, layer in zip(standard.transformer.h, candidate.transformer.h, strict=True):
        assert layer.attn.last_gdn_backend == "fla"
        for name in ("qkv", "rates", "gate", "c_proj"):
            ref = getattr(base.attn, name).weight.grad
            got = getattr(layer.attn, name).weight.grad
            assert ref.norm() > 0 and (got - ref).norm() / ref.norm() < 0.08, name

    with torch.no_grad():
        original = candidate(ids, document_ids=docs)
        edited = candidate(torch.where(second_doc, ids, (ids + 1) % cfg.vocab_size), document_ids=docs)
        torch.testing.assert_close(original[second_doc], edited[second_doc], rtol=0, atol=0)
        candidate(ids[:, :7])
        assert all(b.attn.last_gdn_backend == "scan" for b in candidate.transformer.h)
        cache = KVCache(2, 2, 64, 32, 2, "cuda", torch.bfloat16, **candidate.kv_cache_options())
        candidate(ids[:, :16], kv_cache=cache)
        assert all(b.attn.last_gdn_backend == "chunk_delta" for b in candidate.transformer.h)


def test_cpt_fla_checkpoint_resume(cuda_fla, tmp_path, monkeypatch):
    tok = make_tokenizer()
    cfg = replace(small_config(tok), attention_variant="gdn", sequence_len=48, compute_dtype="bfloat16")
    torch.manual_seed(41)
    model = GPT(cfg)
    model.init_weights()
    parent = tmp_path / "parent"
    save_checkpoint(parent, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    train.write_text('{"text":"the quick brown fox jumps over the lazy dog"}\n', encoding="utf-8")
    valid.write_text('{"text":"a different validation document for language models"}\n', encoding="utf-8")
    argv = ["cpt", "--source-dir", str(parent), "--source-step", "0", "--train", str(train),
            "--validation", str(valid), "--steps", "2", "--device", "cuda", "--compute-dtype", "bfloat16",
            "--save-every", "1", "--execution-mode", "eager"]

    def run(output, flags, *, stop=False):
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", argv + ["--output-dir", str(output)] + flags)
            if not stop:
                return stage_train.main("cpt")
            signals = stage_train.StopSignals()
            patch.setattr(stage_train, "StopSignals", lambda: signals)
            patch.setattr(signals, "install", lambda: None)
            patch.setattr(signals, "restore", lambda: None)
            make_optimizer = stage_train.make_optimizer

            def stop_after_first_update(net, args):
                optimizer = make_optimizer(net, args)
                native = getattr(optimizer, "optimizer", optimizer)
                native.register_step_post_hook(lambda *_: setattr(signals, "requested", True))
                return optimizer

            patch.setattr(stage_train, "make_optimizer", stop_after_first_update)
            with pytest.raises(SystemExit) as exc:
                stage_train.main("cpt")
            assert exc.value.code == 130

    full, split = tmp_path / "full", tmp_path / "split"
    fla = ["--full-sequence-backend", "fla"]
    run(full, fla)
    run(split, fla, stop=True)
    with pytest.raises((RuntimeError, ValueError), match="conflicts with the checkpoint"):
        run(split, ["--resume-step", "1", "--full-sequence-backend", "standard"])
    run(split, ["--resume-step", "1"])

    full_weights, _, _ = load_checkpoint(full, 2, torch.device("cpu"))
    resumed_weights, _, metadata = load_checkpoint(split, 2, torch.device("cpu"))
    assert metadata["stage_resume"]["contract"]["training"]["settings"]["full_sequence_backend"] == "fla"
    torch.testing.assert_close(resumed_weights, full_weights, rtol=0, atol=0)
