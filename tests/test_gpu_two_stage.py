import pytest
import torch

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from tests.tokenizer_test_helpers import make_tokenizer


def engine(device, kv_heads=1):
    tok = make_tokenizer().with_instruction_tokens()
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=64, n_kv_head=kv_heads, vocab_size=tok.get_vocab_size(),
                          sequence_len=128, compute_dtype="float32")).to(device)
    model.init_weights()
    model.configure_attention_backend(torch.device(device), "sdpa")
    return Engine(model.eval(), tok)


@torch.inference_mode()
def drive(runtime, sequence, **options):
    request = runtime.request("把ABC复制给我", max_understanding_tokens=8, max_execution_tokens=8, **options)
    work = next(request)
    seen = []
    for token in sequence:
        seen.append((work.phase, work.ids.cpu().tolist()[0]))
        logits = torch.full((1, 1, runtime.tokenizer.get_vocab_size()), -10., device=runtime.device)
        logits[..., token] = 10.
        try:
            work = request.send(logits)
        except StopIteration as done:
            return done.value, seen
    pytest.fail("Request did not terminate")


def test_reference_cpu_and_explicit_cuda_requirement():
    local = engine("cpu")
    with pytest.raises(ValueError, match="CUDA"):
        InstructionRuntime(local, "two-pass-gpu-resident")
    result = InstructionRuntime(local, "two-pass-reference").generate("复制A", max_understanding_tokens=1)
    assert result["status"] == "failed" and result["execution_finish_reason"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_resident_actual_ids_and_failure_paths():
    runtime = InstructionRuntime(engine("cuda"), "two-pass-gpu-resident")
    t = runtime.tokenizer
    eos = t.encode_special("<|assistant_end|>")
    result, seen = drive(runtime, [97, 97, eos, 65, eos], show_understanding=True)
    assert t.encode("aa") != [97, 97]
    assert seen[3][1] == [t.get_bos_token_id(), t.encode_special("<|execute|>"), t.encode_special("<|user_start|>"),
                          97, 97, t.encode_special("<|user_end|>"), t.encode_special("<|assistant_start|>")]
    assert result["content"] == "A" and result["understanding"] == "aa"
    for seq, reason in (([eos], "empty"), ([0xF0, eos], "invalid_utf8"), ([0xC0], "invalid_utf8"),
                        ([t.get_bos_token_id()], "invalid_control"), ([65]*8, "length")):
        failed, seen = drive(runtime, seq)
        assert failed["understanding_finish_reason"] == reason
        assert all(phase == "understand" for phase, _ in seen)
    limited, _ = drive(runtime, [97, eos], total_budget=2)
    assert limited["execution_finish_reason"] == "total_budget"
    cancelled = runtime.generate("复制A", cancelled=lambda: True)
    assert cancelled["understanding_finish_reason"] == "cancelled"
    with pytest.raises(ValueError, match="context limit"):
        runtime.generate("A"*200)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("sampler", ["eager", "cuda-graph", "compile"])
@torch.inference_mode()
def test_sampling_parity_and_independent_state(sampler):
    runtime = InstructionRuntime(engine("cuda"), "two-pass-gpu-resident", sampler=sampler)
    logits = torch.full((runtime.tokenizer.get_vocab_size(),), -2., device="cuda")
    initial = torch.tensor([0, 0, 1, 1, 8, 7], device="cuda")
    logits[0xF0] = 1.
    _, first, code = runtime.sample(logits, runtime.transitions, initial)
    assert code.item() == 7
    assert first.tolist() == [6, 1, 1, 1, 8, 7]
    saved = first.clone()
    logits[0] = float("nan")
    _, failed, code = runtime.sample(logits, runtime.transitions, initial)
    assert code.item() == 11 and failed[3].item() == 0
    torch.testing.assert_close(first, saved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_chunked_prefill_and_graphed_sampler_match_eager():
    from nanochat.continuous_batch import InstructionBatch

    model = engine("cuda", kv_heads=2)
    eager = InstructionRuntime(model, "two-pass-gpu-resident")
    chunked = InstructionRuntime(model, "two-pass-gpu-resident", sampler="cuda-graph", prefill_chunk_size=3)
    calls = []
    forward = chunked.forward

    def trace(ids, cache, position):
        calls.append((ids.size(1), position, ids.size(0)))
        return forward(ids, cache, position)

    chunked.forward = trace
    question = "把ABC复制给我"
    options = dict(max_understanding_tokens=8, max_execution_tokens=8, show_understanding=True)
    expected = eager.generate(question, **options)
    assert chunked.generate(question, **options) == expected
    assert calls[:2] == [(3, 0, 1), (3, 3, 1)]
    calls.clear()
    scheduler = InstructionBatch(chunked, batch_size=2, max_understanding_tokens=8, show_understanding=True)
    scheduler.submit(question, 8)
    scheduler.submit(question, 8)
    events = []
    while scheduler.pending or scheduler.active:
        events.extend(scheduler.tick())
    assert not scheduler.take_errors()
    assert [event.result for event in events] == [expected, expected]
    assert calls[:2] == [(3, 0, 2), (3, 3, 2)]
