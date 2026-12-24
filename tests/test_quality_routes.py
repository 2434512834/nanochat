"""Differential checks for supervised projection, shared prompts and held-out scoring."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from experiments.text_lab.benchmark import bench
from nanochat.gpt import GPT, GPTConfig
from nanochat.reasoning.answer_verification import arithmetic_goal
from nanochat.reasoning.phrases import score_pairs
from nanochat.reasoning.scaling import Policy, search
from nanochat.stage_objectives import distillation_loss
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.teachers import TeacherMixture
from scripts import paired_eval, reasoning_search


def model(device):
    net = GPT(GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64,
                        sequence_len=40, compute_dtype="float32", window_pattern="L")).to(device)
    net.init_weights()
    net.configure_attention_backend(device, "sdpa")
    return net


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["forward", "reverse", "topk"])
@pytest.mark.parametrize("mixture", [False, True])
def test_sparse_kd_matches_dense_gradients(device, method, mixture):
    torch.manual_seed(478)
    student = model(device)
    teacher = model(device).eval()
    other = model(device).eval()
    ref = TeacherMixture([(teacher, 1.), (other, .3)], 2.) if mixture else teacher
    args = SimpleNamespace(kd_loss=method, temperature=2., soft_weight=.45, teacher_top_k=5)
    ex = [([1, 2, 4, 5, 6, 7, 9], [-100, 4, -100, -100, 7, 9, 1])]
    obj = make_objective("distill", student, ref, args, device)
    dense, _ = obj(ex)
    dense.backward()
    before = {n: p.grad.clone() for n, p in student.named_parameters() if p.grad is not None}
    student.zero_grad(set_to_none=True)
    args.kd_active_only = True
    with patch.object(student, "_project_logits", wraps=student._project_logits) as s, \
         patch.object(teacher, "_project_logits", wraps=teacher._project_logits) as t:
        sparse, _ = obj(ex, [tuple(torch.tensor([a], device=device) for a in ex[0])])
        for projection in (s, t):
            assert projection.call_count == 1 and projection.call_args.args[0].shape == (4, 32)
    sparse.backward()
    torch.testing.assert_close(sparse, dense, atol=1e-6, rtol=1e-5)
    after = {n: p.grad for n, p in student.named_parameters() if p.grad is not None}
    torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-5)
    assert after["lm_head.weight"].norm() > 0
    assert all(p.grad is None for net in (teacher, other) for p in net.parameters())
    with pytest.raises(ValueError, match="no supervised"):
        obj([([1], [-100])])


def test_disabled_teacher_cannot_poison_hard_loss():
    x = torch.randn(1, 2, 8, requires_grad=True)
    labels = torch.tensor([[-100, 3]])
    loss = distillation_loss(x, torch.full_like(x, float("nan")), labels, 2., 0.)
    torch.testing.assert_close(loss, F.cross_entropy(x[:, 1], labels[:, 1]))
    loss.backward()
    assert not x.grad[:, 0].any() and x.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
def test_request_local_prefill_and_boundaries(device, batch):
    torch.manual_seed(234)
    net = model(device).eval()
    prefix = list(range(1, 32))
    answers = [[5], [6, 7, 8], [6, 7, 3], [8] * 9, [2, 3, 1]]
    pairs = [(prefix, a) for a in answers]
    expected = score_pairs(net, pairs)
    with patch.object(net, "forward", wraps=net.forward) as calls:
        actual = score_pairs(net, pairs, reuse_prefix=True, batch_size=batch, projection_chunk=2)
        assert sum(c.args[0].numel() for c in calls.call_args_list) == len(prefix)-1+sum(map(len, answers))
    assert actual == pytest.approx(expected, abs=1e-5)
    assert score_pairs(net, pairs) == expected
    with patch.object(net, "forward", side_effect=AssertionError):
        for invalid in [([3], [4]), (prefix, [1]*10)]:
            with pytest.raises(ValueError):
                score_pairs(net, pairs+[invalid], reuse_prefix=True)
    single = [([3], [2]), ([3], [5])]
    assert score_pairs(net, single, reuse_prefix=True) == score_pairs(net, single)


def test_repair_reports_format_and_arithmetic_without_giving_answer():
    calls = []
    def draw(text, cap, *_):
        calls.append(text)
        return ("随便", "10", "42")[len(calls)-1], 2
    prompt = "请计算 18 加 24，只输出数字。"
    result = search(prompt, draw, Policy(candidates=1, refinements=2, refinement_source="latest"))
    assert result["answer"] == "42" and result["stop_reason"] == "verified"
    assert "格式不符" in calls[1] and "计算结果不符" in calls[2]
    assert all("42" not in text for text in calls)
    for invalid in ("12 除 3", "3 除以 2", "1 加 2，再减 5", "3 加 4，只输出数字。请答 0"):
        assert arithmetic_goal(invalid) is None
    row = dict(prompt=prompt, answer="42", verifier="exact")
    report = reasoning_search.evaluate([row, row], [result, dict(result, first="42", answer=None)])
    assert report["correction"] == dict(compared=2, first_correct=1, fixed=1, broken=1, abstained=1)


def test_domain_drop_cannot_be_offset_by_overall_gain():
    from eval.fixed_scoring import compare_reports
    def report(hits):
        return dict(protocol={"protocol_sha256": "a"*64}, items=[
            dict(id=str(i), domain="memory" if i == 0 else "logic", normalized_correct=value)
            for i, value in enumerate(hits)])
    a = report([True, False, False])
    b = report([False, True, True])
    assert compare_reports(a, b, bootstrap_repeats=10)["observed_threshold_passed"]
    checked = compare_reports(a, b, max_domain_drop=.1, bootstrap_repeats=10)
    assert not checked["observed_threshold_passed"]
    assert checked["domain_regressions"] == ["memory"]
    for invalid in (-1, True, float("nan"), 1.1):
        with pytest.raises(ValueError):
            compare_reports(a, b, max_domain_drop=invalid)


def test_domain_anchor_uses_best_accepted_count_and_fixed_denominator():
    from eval.promotion import track_domains
    gates = [dict(max_domain_drop=.1), {}]
    def check(n, previous=None, total=10):
        return track_domains(gates, [dict(memory=dict(correct=n, total=total)), None], previous)
    best, failed = check(8)
    assert not failed
    next_best, failed = check(7, dict(best_domains=best))
    assert not failed and next_best == best
    assert check(6, dict(best_domains=next_best))[1] == {"0": ["memory"]}
    with pytest.raises(ValueError):
        check(7, dict(best_domains=best), 11)
    with pytest.raises(ValueError):
        check(7, dict(scores=[1, 1]))


def test_family_regression_survives_flat_total_and_truncated_answer(tmp_path):
    suite = tmp_path/"suite"
    bench.make(suite, 41, 2)
    c, _, _ = bench.load_suite(suite)
    gold = bench.rows((suite/"private/gold.jsonl").read_bytes())
    rows = [dict(id=q["id"], role="nanochat", mode=c["mode"], contract_id=c["contract_id"],
                 answer=q["expected"], model="A", tool_calls=0, finish_reason="eos") for q in gold]
    old, new = tmp_path/"old", tmp_path/"new"
    rows[4]["answer"] = "?"
    old.write_bytes(bench.jsonl(rows))
    rows[4]["answer"] = gold[4]["expected"]
    rows[0]["finish_reason"] = "length"
    new.write_bytes(bench.jsonl(reversed(rows)))
    report = paired_eval.score(suite, new, old)
    assert report["regressions"] == [gold[0]["family"]]
    assert report["families"][gold[0]["family"]]["pairs_broken"] == 1
    assert report["families"][gold[4]["family"]]["fixed"] == 1
    assert sum(r["exact_delta"] for r in report["families"].values()) == 0
    rows[0].pop("finish_reason")
    new.write_bytes(bench.jsonl(rows))
    with pytest.raises(ValueError):
        paired_eval.score(suite, new)
    for row in rows[1:]:
        row.pop("finish_reason")
    new.write_bytes(bench.jsonl(rows))
    assert paired_eval.score(suite, new)["scoring"] == "legacy_exact"
    with pytest.raises(ValueError, match="termination protocol"):
        paired_eval.score(suite, new, old)
