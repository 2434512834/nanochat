"""Dynamo graph lifetime and model semantics at the GPT compile entry."""

import gc
import weakref

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpt_compile import compile_gpt


def test_multiple_gpt_modes_have_independent_frame_caches():
    class Backend:
        calls = 0

        def __call__(self, graph, inputs):
            self.calls += 1
            return graph.forward

    backend = Backend()
    handles = []
    prior_precision = torch.get_float32_matmul_precision()
    limit = torch._dynamo.config.recompile_limit
    try:
        for vocab in (64, 128, 192, 256, 320):
            model = GPT(GPTConfig(vocab_size=vocab, sequence_len=16, n_layer=1,
                                  n_embd=32, n_head=2, n_kv_head=2, compute_dtype="float32"))
            model.init_weights()
            model.configure_attention_backend("cpu", "sdpa")
            handles.append(compile_gpt(model, backend=backend, fullgraph=True, dynamic=True))
        for _ in range(2):
            for compiled in handles:
                for training in (True, False):
                    compiled.train(training)
                    ids = torch.randint(64, (2, 8), generator=torch.Generator().manual_seed(5))
                    targets = ids.roll(1, 1) if training else None
                    torch.set_float32_matmul_precision("high" if training else "highest")
                    with torch.set_grad_enabled(training):
                        model = compiled._orig_mod
                        expected = model(ids, targets=targets)
                        actual = compiled(ids, targets=targets)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        if training:
                            param = model.lm_head.weight
                            actual_grad, = torch.autograd.grad(actual, param)
                            expected_grad, = torch.autograd.grad(expected, param)
                            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
                            assert actual_grad.count_nonzero() > 0
            assert backend.calls == 2 * len(handles)
        assert torch._dynamo.config.recompile_limit == limit
    finally:
        torch.set_float32_matmul_precision(prior_precision)


def test_compiled_handle_preserves_model_caller_and_can_be_released():
    model = GPT(GPTConfig(vocab_size=64, sequence_len=16, n_layer=1,
                          n_embd=32, n_head=2, n_kv_head=2, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model.register_forward_hook(lambda module, args, output: output + 1)
    compiled = compile_gpt(model, backend="eager", fullgraph=True).eval()
    ids = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        torch.testing.assert_close(compiled(ids), model(ids), rtol=0, atol=0)
    assert not model.training
    assert tuple(compiled.state_dict()) == tuple(f"_orig_mod.{name}" for name in model.state_dict())
    assert list(map(id, compiled.parameters())) == list(map(id, model.parameters()))
    references = weakref.ref(compiled), weakref.ref(model)
    del compiled, model
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 grouped SDPA")
@pytest.mark.parametrize("heads", [1, 2])
def test_cuda_bf16_grouped_eval_can_capture_fullgraph(heads):
    with torch.device("cuda"):
        model = GPT(GPTConfig(vocab_size=64, sequence_len=16, n_layer=2,
                              n_embd=64, n_head=4, n_kv_head=heads, compute_dtype="bfloat16"))
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    model.eval()
    compiled = compile_gpt(model, backend="eager", fullgraph=True, dynamic=True)
    ids = torch.randint(64, (2, 8), device="cuda")
    with torch.no_grad():
        reference = model(ids)
        torch.testing.assert_close(compiled(ids), reference, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(ids), reference, rtol=0, atol=0)
