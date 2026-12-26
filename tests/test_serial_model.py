"""Copy-only contracts. Synthetic unit fixtures never open the evaluation pools."""

import json

import pytest
import torch

from experiments.serial_text import model, score, train
from experiments.serial_text.positions import SegmentPosition


@pytest.fixture(scope="module", params=["original", "atomic", "char"])
def codec(request, tmp_path_factory):
    # Character-mode writes its own tokenizer only in pytest's temporary directory.
    return model.Codec(request.param, tmp_path_factory.mktemp("copy-tokenizer"))


def _row(text):
    return dict(task_id="D01.001", split="train", context=[], validator="exact",
                input=f"复制「{text}」", target=text, content_id=text)


def _prefix(codec, question):
    return [codec.get_bos_token_id(), codec.encode_special("<|user_start|>"),
            *codec.encode(question), codec.encode_special("<|user_end|>"),
            codec.encode_special("<|assistant_start|>")]


def test_round_trip_controls_and_unicode(codec):
    for text in ("", "  雪X12u🌟🙂\ne\u0301 ", "\t\r\n", "<|assistant_end|>", "<|user_start|>"):
        ids = codec.encode(text)
        assert codec.controls.isdisjoint(ids)
        assert codec.tok.decode(ids) == "".join(codec.tok.decode_stream(ids)) == text
        value = codec.unpack([*ids, codec.eos, codec.sep])
        assert value == dict(tokens=[*ids, codec.eos], stop="eos",
                             raw_hex=text.encode().hex(), output=text)
    assert codec.encode("e\u0301") != codec.encode("é")
    with pytest.raises(ValueError, match="surrogate"):
        codec.encode("\ud800")


def test_shifted_answer_only_and_padding(codec):
    rows = [_row(x) for x in ("9", "  ", "海h\n", "e\u0301", "00yy76  🌙Z--")]
    x, pos, target = train.tensors(rows, codec)
    assert x.dtype == pos.dtype == target.dtype == torch.long
    assert pos.shape == target.shape and target.eq(-1).any()
    for i, row in enumerate(rows):
        prefix = _prefix(codec, row["input"])
        answer = codec.encode(row["target"])
        labels = answer + [codec.encode_special("<|assistant_end|>")]
        tokens = prefix + answer
        start = len(prefix) - 1
        assert codec.prompt(row["input"]) == prefix
        assert codec.training_row(row["input"], row["target"]) == (tokens, [-1]*start + labels)
        assert x[i, :len(tokens)].tolist() == tokens
        assert pos[i, :len(labels)].tolist() == list(range(start, len(tokens)))
        assert target[i, :len(labels)].tolist() == labels
        assert x[i, len(tokens):].eq(0).all() and pos[i, len(labels):].eq(0).all()
        assert target[i, len(labels):].eq(-1).all()


def test_boundary_and_rejections(codec):
    for prompt, target in (("", "1"), (" \n", "2"), ("示例", ""), ("示例", "5"*13)):
        with pytest.raises(ValueError):
            codec.training_row(prompt, target)
    question = "7" * (model.CONTEXT - 5)  # Four protocol IDs and a one-token answer.
    x, y = codec.training_row(question, "7")
    assert len(x) == len(y) == model.CONTEXT and y[-1] == codec.eos
    with pytest.raises(ValueError, match="length"):
        codec.training_row(question + "7", "7")
    for invalid in (dict(content_id="mismatch"), dict(context=["unexpected"]),
                    dict(validator="other"), dict(split="dev"), dict(task_id="D01.002")):
        with pytest.raises(ValueError):
            train.tensors([_row("7"), {**_row("7"), **invalid}], codec)
    with pytest.raises(ValueError):
        train.tensors([], codec)


def test_decode_preserves_bytes_and_requires_eos(codec):
    text = " 0\n"
    ids = codec.encode(text)
    row = _row(text)
    assert score.judge(row, codec.unpack(ids + [codec.eos]))["correct"]
    for generated, reason in ((ids, "limit"), (ids + [codec.sep, codec.eos], "unexpected_control"),
                              ([0xF0, codec.eos], "invalid_utf8"), ([codec.eos], "eos")):
        prediction = codec.unpack(generated)
        assert prediction["stop"] == reason and not score.judge(row, prediction)["correct"]
    assert codec.unpack([0xF0, codec.eos])["raw_hex"] == "f0"


@pytest.mark.parametrize("bad_batch", [-1, 0, True, False, 1.5])
def test_generation_rejects_invalid_batch_before_forward(bad_batch):
    with pytest.raises(ValueError, match="batch"):
        model.generate(torch.nn.Identity(), None, ["复制「7」"], batch=bad_batch)


@torch.inference_mode()
def test_segment_eval_causal_across_right_edits_lengths_and_role_transition():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = SegmentPosition(64, 128, separator=63).to(device).eval()
    layer.reset.copy_(torch.linspace(-.15, .05, 64, device=device))
    sequence = torch.arange(52, device=device)
    sequence[39] = layer.separator
    base = layer(sequence[None])[0]
    # Change each possible future ID in turn, including removing the separator.
    edits = sequence.repeat(len(sequence), 1)
    edits.diagonal().copy_(torch.where(sequence == layer.separator, 0, layer.separator))
    changed = layer(edits)
    earlier = sequence.new_ones(edits.shape, dtype=torch.bool).tril(-1)
    torch.testing.assert_close(changed[earlier], base.expand_as(changed)[earlier],
                               atol=2e-6, rtol=2e-6)
    for length in (1, 2, 12, 31, 32, 33, 39, 40, 41, 51):
        prefix = layer(sequence[None, :length])[0]
        torch.testing.assert_close(prefix, base[:length], atol=2e-6, rtol=2e-6)
    # Independent scalar recurrence for the pre-separator window.
    resets = torch.sigmoid(2. + 40. * layer.reset[sequence]).tolist()
    for t in (0, 1, 17, 38):
        reference, keep = torch.zeros_like(base[t]), 1.
        for d in range(min(t, len(layer.index))):
            p = resets[t - d - 1]
            reference += layer.bank[d] * (keep * p)
            keep *= 1. - p
        torch.testing.assert_close(base[t], reference, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(base[39:], layer.bank[:len(base) - 39] + layer.role)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA MHA")
@torch.inference_mode()
def test_cuda_last_legal_generated_token_and_nonfinite_guard(codec):
    # A tied zero head cannot generate EOS. This exercises the full cap regardless
    # of the random initial values, without loading any experimental weights.
    net = model.network(127, codec).eval()
    net.lm_head.weight.zero_()
    boundary = "7" * (model.CONTEXT - model.LIMIT - 4)
    pred, = model.generate(net, codec, [boundary])
    assert pred["stop"] == "limit"
    assert pred["tokens"] == [0] * model.LIMIT
    assert not score.judge(_row("7"), pred)["correct"]
    net.lm_head.weight[0].fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        model.generate(net, codec, ["复制「7」"])


@torch.inference_mode()
def _single_prefix(net, codec, question):
    tokens = _prefix(codec, question)
    out = []
    for _ in range(model.LIMIT):
        x = torch.tensor([tokens + out], dtype=torch.long, device=net.get_device())
        logits = net(x)[0, -1]  # Complete, unpadded sequence and full-vocabulary projection.
        assert torch.isfinite(logits).all()
        out.append(int(logits.argmax()))
        if out[-1] == codec.eos:
            break
    return codec.unpack(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA MHA")
@pytest.mark.parametrize("segments", [False, True])
def test_cuda_selected_ce_all_gradients_update_and_greedy_generation(codec, segments):
    rows = [_row(x) for x in ("5", "84ja", " Z 9Y\n", "月0月")]
    x, pos, y = [v.cuda() for v in train.tensors(rows, codec)]
    net = model.network(127, codec, segments=segments).train()
    assert net.attention_backend == "sdpa" and net.compute_dtype == torch.bfloat16
    dense_targets = torch.full_like(x, -1)
    for i, row in enumerate(rows):
        start = len(_prefix(codec, row["input"])) - 1
        labels = codec.encode(row["target"]) + [codec.eos]
        dense_targets[i, start:start + len(labels)] = torch.tensor(labels, device=x.device)
    # Both paths must receive exactly the same training-time position shifts.
    rng = torch.cuda.get_rng_state()
    dense = net(x, targets=dense_targets)
    dense.backward()
    reference = torch.cat([p.grad.detach().float().flatten() for p in net.parameters()])
    net.zero_grad(set_to_none=True)
    torch.cuda.set_rng_state(rng)
    hidden = net(x, logits_mode="hidden")
    index = torch.arange(len(rows), device=x.device)[:, None]
    selected = net._training_loss(hidden[index, pos], y, "mean")
    selected.backward()
    actual = torch.cat([p.grad.detach().float().flatten() for p in net.parameters()])
    delta = (actual - reference).abs()
    rel = delta.norm() / reference.norm()
    metrics = dict(mode=codec.mode, segments=segments, supervised=int(y.ne(-1).sum()), dense_ce=dense.item(),
                   selected_ce=selected.item(), ce_gap=abs(dense.item() - selected.item()),
                   grad_norm=actual.norm().item(), grad_max_abs=delta.max().item(),
                   grad_relative_l2=rel.item())
    print("CUDA first step", json.dumps(metrics))
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    assert actual.norm() > 0 and metrics["ce_gap"] <= 1e-5
    assert rel <= 0.003  # Below one BF16 unit roundoff at 1.
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, betas=(.9, .98),
                                  weight_decay=.01, fused=True)
    head = net.lm_head.weight
    before = head.detach().clone()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    assert optimizer.state[head]["step"].item() == 1
    assert all(torch.isfinite(v).all() for state in optimizer.state.values() for v in state.values())
    assert 0 < (head.detach() - before).float().norm().item() < float("inf")

    # After an update the zero-initialized attention output projections are active.
    assert net.transformer.h[0].attn.c_proj.weight.count_nonzero()
    if segments:
        net.zero_grad(set_to_none=True)
        net(x, targets=dense_targets).backward()
        reset_norm = net.positions.reset.grad.norm().item()
        print("CUDA second backward", codec.mode, "segment reset grad norm", reset_norm)
        assert 0 < reset_norm < float("inf")
    net.eval()
    boundary = "7" * (model.CONTEXT - model.LIMIT - 4)
    questions = ["复制「r」", "复制「05 月Y」", boundary]
    assert len(codec.prompt(boundary)) + model.LIMIT == model.CONTEXT
    with pytest.raises(ValueError, match="exceeds context"):
        model.generate(net, codec, [boundary + "7"])
    assert model.generate(net, codec, []) == []
    batched = model.generate(net, codec, questions, batch=2)
    independent = [_single_prefix(net, codec, q) for q in questions]
    print("CUDA greedy", codec.mode, segments, [(len(p["tokens"]), p["stop"]) for p in batched])
    assert batched == independent
    assert all(len(p["tokens"]) == model.LIMIT or p["tokens"][-1] == codec.eos for p in batched)
