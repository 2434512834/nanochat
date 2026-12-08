from dataclasses import replace
from datetime import timedelta

import pytest
import torch

from chat.engine import Engine, filter_logits, sample_next_token
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.post_training.rollout_buffer import RolloutBatch, RolloutBuffer


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"top_k": 1},
        {"top_k": 3},
        {"top_p": 0.7},
        {"top_k": 3, "top_p": 0.7},
        {
            "temperature": 0.8,
            "repetition_penalty": 1.2,
            "presence_penalty": 0.3,
            "frequency_penalty": 0.2,
            "token_histories": [[1, 1], [2]],
            "logits_softcap": 2.0,
        },
    ],
)
def test_sampling_logprobs_use_multinomial_weights_without_changing_rng(monkeypatch, options):
    original = torch.multinomial
    draws = []

    def record(weights, *args, **kwargs):
        indices = original(weights, *args, **kwargs)
        draws.append((weights, indices))
        return indices

    monkeypatch.setattr(torch, "multinomial", record)
    logits = torch.tensor([[0.2, 0.5, 1.0, 1.7], [-0.1, 1.9, 0.7, 1.0]])
    plain_rng = torch.Generator().manual_seed(7)
    audit_rng = torch.Generator().manual_seed(7)
    plain = sample_next_token(logits, plain_rng, **options)
    tokens, logprobs = sample_next_token(logits, audit_rng, return_logprobs=True, **options)

    assert len(draws) == 2
    weights, indices = draws[-1]
    normalized = weights.double() / weights.double().sum(dim=-1, keepdim=True)
    torch.testing.assert_close(logprobs, normalized.gather(-1, indices).log().float())
    assert torch.equal(plain, tokens)
    assert torch.equal(plain_rng.get_state(), audit_rng.get_state())


def test_greedy_logprobs_are_rejected():
    with pytest.raises(ValueError, match="positive temperature"):
        sample_next_token(torch.zeros(1, 3), None, temperature=0, return_logprobs=True)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_sampling_boundary_distributions(device):
    tied = torch.zeros((64, 4), device=device)
    for options in ({"top_k": 1}, {"top_p": 0.25}, {"top_k": 2, "top_p": 0.5}):
        token, logprob = sample_next_token(
            tied, torch.Generator(device=device).manual_seed(42), **options, return_logprobs=True,
        )
        assert token.unique().numel() == 1
        torch.testing.assert_close(logprob, torch.zeros_like(logprob))

    stable = torch.tensor([[2.0, 1.0, float("-inf")]], device=device, dtype=torch.bfloat16)
    for temperature in (1e-40, 5e-324):
        for top_k in (None, 2):
            token, logprob = sample_next_token(
                stable, None, temperature=temperature, top_k=top_k, return_logprobs=True,
            )
            assert token.item() == 0
            assert logprob.item() == 0
    assert filter_logits(tied, top_k=2).isfinite().sum(dim=-1).eq(2).all()


class Tokenizer:
    def get_stop_token_ids(self):
        return set()


def make_batch(sequence, mask, sampled, device="cpu"):
    inputs = torch.tensor([sequence[:-1]], device=device)
    valid_mask = torch.tensor([mask[1:]], device=device, dtype=torch.bool)
    targets = torch.tensor([sequence[1:]], device=device).masked_fill(~valid_mask, -1)
    return RolloutBatch(
        inputs=inputs,
        targets=targets,
        rewards=torch.zeros(1, device=device),
        advantages=torch.zeros(1, device=device),
        valid_mask=valid_mask,
        sampling_logprobs=torch.tensor([sampled[1:]], device=device),
    )


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    ("device", "dtype", "atol"),
    [
        ("cpu", torch.float32, 1e-5),
        pytest.param("cuda", torch.float32, 1e-5, marks=requires_cuda),
        pytest.param("cuda", torch.bfloat16, 1e-2, marks=requires_cuda),
    ],
)
def test_engine_to_replay_logprobs_with_compaction_eos_and_padding(device, dtype, atol):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    with attention_backend("sdpa"):
        check_engine_to_replay_logprobs(device, dtype, atol)


def check_engine_to_replay_logprobs(device, dtype, atol):
    torch.manual_seed(29)
    model = GPT(
        GPTConfig(sequence_len=16, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16)
    )
    model.init_weights()
    model.to(device=device, dtype=dtype).eval()
    engine = Engine(model, Tokenizer())
    prompt = [2, 3, 4]
    options = dict(num_samples=3, max_tokens=5, top_k=0, seed=9)
    probe, _ = engine.generate_batch(prompt, **options)
    terminal = probe[0][len(prompt)]
    options.update(stop_token_ids=[terminal])
    sequences, masks, sampled = engine.generate_batch(
        prompt, include_terminal_tokens=True, return_logprobs=True, **options
    )
    assert (sequences, masks) == engine.generate_batch(
        prompt, include_terminal_tokens=True, **options
    )
    clipped, clipped_masks, clipped_logprobs = engine.generate_batch(
        prompt, return_logprobs=True, **options
    )
    assert sequences[0][-1] == terminal and masks[0][-1] == 1
    assert len(set(map(len, sequences))) > 1
    buffer = RolloutBuffer()
    for i, (sequence, mask, logprobs) in enumerate(zip(sequences, masks, sampled, strict=True)):
        assert len(sequence) == len(mask) == len(logprobs)
        assert logprobs[:len(prompt)] == [0.0] * len(prompt)
        keep = len(sequence) - int(sequence[-1] == terminal)
        assert clipped[i] == sequence[:keep]
        assert clipped_masks[i] == mask[:keep]
        assert clipped_logprobs[i] == logprobs[:keep]
        buffer.append(make_batch(sequence, mask, logprobs, device=device))

    diffs = []
    model.train()
    with torch.no_grad():
        for batch in buffer.minibatches(2):
            training = -model(batch.inputs, batch.targets, loss_reduction="none").view_as(batch.inputs)
            assert not batch.sampling_logprobs[~batch.valid_mask].any()
            diffs.append((training - batch.sampling_logprobs).abs()[batch.valid_mask])
    diffs = torch.cat(diffs)
    assert diffs.numel() == sum(map(sum, masks))
    print(
        f"{device} {dtype} audit tokens={diffs.numel()} "
        f"max={diffs.max().item():.9g} mean={diffs.mean().item():.9g}"
    )
    torch.testing.assert_close(diffs, torch.zeros_like(diffs), atol=atol, rtol=0)


def test_rollout_sampling_logprobs_validation_and_legacy_compatibility():
    batch = make_batch([2, 3, 4], [0, 0, 1], [0.0, 0.0, -1.0])
    buffer = RolloutBuffer()
    legacy = replace(batch, sampling_logprobs=None)
    buffer.append(legacy)
    assert buffer.as_batch().sampling_logprobs is None
    with pytest.raises(ValueError, match="present for every batch or none"):
        buffer.append(batch)
    with pytest.raises(ValueError, match="floating point and match targets"):
        replace(batch, sampling_logprobs=torch.ones_like(batch.targets))
    with pytest.raises(ValueError, match="detached"):
        replace(batch, sampling_logprobs=batch.sampling_logprobs.requires_grad_())


def check_sampling_logprob_collectives(rank, rendezvous):
    import torch.distributed as dist

    from scripts.rl.chat_rl import summarize_sampling_logprob_audit

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        token_count = torch.tensor(rank + 1)
        dist.all_reduce(token_count)
        for bad_rank in (None, 1):
            metrics = summarize_sampling_logprob_audit(
                torch.tensor(float(rank + 1)),
                torch.tensor(float(rank + 1)),
                torch.tensor(int(rank == bad_rank)),
                token_count.item(),
                ddp=True,
            )
            assert metrics == {
                "sampling_logprob_max_abs_diff": 2.0 if bad_rank is None else None,
                "sampling_logprob_mean_abs_diff": 1.0 if bad_rank is None else None,
                "sampling_logprob_count": 3,
                "sampling_logprob_nonfinite_count": int(bad_rank is not None),
            }
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_two_rank_sampling_logprob_audit_collectives(tmp_path):
    torch.multiprocessing.spawn(
        check_sampling_logprob_collectives,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )
