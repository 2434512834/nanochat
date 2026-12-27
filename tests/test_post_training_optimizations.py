"""Dense references and failure cases for the optional post-training paths."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from eval.loss_eval import evaluate_sft_metrics
from nanochat.checkpoint_manager import optimizer_restore_guard
from nanochat.gpt import GPT
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.stage_objectives import dpo_margin_loss
from nanochat.stage_prefetch import batches, pair_tensors
from nanochat.supervised_loss import resolve_region_weights
from nanochat.training_routes.actor_critic import ActorCritic
from nanochat.training_routes.conditional_kd import sample_candidates
from nanochat.training_routes.continual import Continual
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.policy import action_rows, token_logps, trajectory_plan
from nanochat.training_routes.stage_optimizer import CPUAdamW
from nanochat.training_routes.stage_options import stage_settings
from scripts.rlvr_train import backward_group
from test_checkpoint_manager import make_tokenizer, small_config


def _model(seed):
    config = small_config(make_tokenizer())
    config.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GPT(config)
        model.init_weights()
        model.configure_attention_backend(torch.device("cpu"), "sdpa")
    return model


def test_disabled_options_do_not_change_stage_contract():
    args = SimpleNamespace(rlvr_active_only=False, reference_cache_size=0, batch_preference_pairs=False)
    assert stage_settings(args) == {}
    args.reference_cache_size = 8
    assert stage_settings(args) == {"reference_cache_size": 8}
    args.reference_cache_size, args.rlvr_active_only = 0, True
    assert stage_settings(args) == {"rlvr_active_only": True}
    args.rlvr_active_only, args.batch_preference_pairs = False, True
    assert stage_settings(args) == {"batch_preference_pairs": True}


@pytest.mark.parametrize("kind", ["dpo", "ipo", "orpo", "simpo"])
@pytest.mark.parametrize("flat,prefetch", [(True, True), (False, False)])
def test_batched_preference_preserves_both_sums_and_updates(kind, flat, prefetch):
    actor = _model(4)
    control = _model(4)
    control.load_state_dict(actor.state_dict())
    ref = _model(5).eval().requires_grad_(False) if kind in ("dpo", "ipo") else None
    args = SimpleNamespace(preference=kind, beta=.2, simpo_margin=.5, skip_prompt_logits=prefetch,
                           flat_completion_ce=flat)
    # Both EOS targets count. An intervening observation conditions the next action.
    pair = (([1, 2, 3, 4, 5, 6], [-100, 3, 4, -100, 6, 7]),
            ([1, 2, 8], [-100, 8, 7]))
    expected = make_objective("dpo", control, ref, args, "cpu")(pair)
    expected[0].backward()
    calls, projections = [], []
    for net in (actor, ref):
        if net is not None:
            net.register_forward_pre_hook(lambda _, xs: calls.append((xs[0], torch.is_grad_enabled())))
            net.lm_head.register_forward_pre_hook(lambda _, xs: projections.append(xs[0].shape[:2]))
    args.batch_preference_pairs = True
    actual = make_objective("dpo", actor, ref, args, "cpu")(pair, pair_tensors(pair) if prefetch else None)
    actual[0].backward()
    assert [grad for _, grad in calls] == ([False, True] if ref is not None else [True])
    assert all(x.tolist() == [pair[0][0], [1, 2, 8, 0, 0, 0]] for x, _ in calls)
    assert projections == [(1, 6)] * len(calls)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    if ref is not None:
        assert all(p.grad is None for p in ref.parameters())
    for p, q in zip(actor.parameters(), control.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-5)
    for net in (actor, control):
        torch.optim.SGD(net.parameters(), lr=.05).step()
    torch.testing.assert_close(actor.state_dict(), control.state_dict(), rtol=2e-5, atol=2e-5)


def test_batched_preference_equal_lengths_and_bad_inputs():
    model = _model(4)
    ref = _model(4).eval().requires_grad_(False)
    args = SimpleNamespace(preference="dpo", beta=.2, simpo_margin=.5, batch_preference_pairs=True)
    objective = make_objective("dpo", model, ref, args, "cpu")
    good = ([1, 2], [-100, 3])
    other = ([1, 2], [-100, 4])
    assert objective((good, other))[1].item() == 0
    for bad in ((good,), (good, ([1], [-100])), (good, ([1], [-100, 3]))):
        with pytest.raises(ValueError):
            objective(bad)
    with pytest.raises(ValueError, match="Prefetched"):
        objective((good, other), pair_tensors((good, ([1], [4]))))
    with pytest.raises(ValueError, match="require a reference"):
        make_objective("dpo", model, None, args, "cpu")
    for opts in (dict(reference_cache_size=2), dict(expert_parallel=True),
                 dict(online_reward="online"), dict(preference="kto")):
        with pytest.raises(ValueError, match="offline dense pairs"):
            make_objective("dpo", model, ref, SimpleNamespace(**(vars(args) | opts)), "cpu")
    model.config.experts = 2
    with pytest.raises(ValueError, match="offline dense pairs"):
        make_objective("dpo", model, ref, args, "cpu")


@pytest.mark.parametrize("kind", ["dpo", "ipo"])
def test_reference_cache_exact_masks_eviction_and_model_reload(kind):
    actor = _model(4)
    ref = _model(5).eval().requires_grad_(False)
    args = SimpleNamespace(preference=kind, beta=.2, simpo_margin=.5, skip_prompt_logits=True)
    a = ([1, 2, 3, 4], [-100, 3, -100, 5])
    b = ([1, 2, 3, 4], [-100, 3, 4, 5])
    c = ([9, 2, 3, 4], [-100, 3, 4, 5])
    dense = make_objective("dpo", actor, ref, args, "cpu")
    expected, margin = dense((a, b))
    expected.backward()
    grads = [p.grad for p in actor.parameters()]
    actor.zero_grad(set_to_none=True)
    calls = []
    ref.register_forward_pre_hook(lambda _, xs: calls.append(xs[0].shape))
    args.reference_cache_size = 2
    cached = make_objective("dpo", actor, ref, args, "cpu")
    with torch.no_grad():
        cached((a, b))
    loss, actual = cached((a, b), pair_tensors((a, b)))
    loss.backward()
    assert len(calls) == 2
    torch.testing.assert_close((loss, actual), (expected, margin))
    torch.testing.assert_close([p.grad for p in actor.parameters()], grads)
    assert all(p.grad is None for p in ref.parameters())
    cached((a, c))  # refresh a, then evict b
    cached((a, b))
    assert len(calls) == 4
    ref.load_state_dict(_model(9).state_dict())
    cached((a, b))
    assert len(calls) == 6
    ref.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        cached((a, b))


@pytest.mark.parametrize("opts", [{"online_reward": "live"}, {"preference": "kto"},
                                  {"expert_parallel": True}, {"reference_cache_size": -1}])
def test_invalid_reference_cache_contracts(opts):
    args = SimpleNamespace(**({"preference": "dpo", "reference_cache_size": 2} | opts))
    with pytest.raises(ValueError, match="frozen"):
        make_objective("dpo", _model(1), _model(2).eval().requires_grad_(False), args, "cpu")


def test_dpo_positive_infinite_margin_is_not_a_successful_zero_loss():
    loss, margin = dpo_margin_loss(torch.tensor(1.), torch.tensor(-torch.inf), .1)
    assert not torch.isfinite(loss) and not torch.isfinite(margin)


TRAJECTORY = ([1, 2, 3, 4, 5, 6, 7], [-100, 3, 4, -100, -100, 7, 8])


@pytest.mark.parametrize("ppo", [False, True])
@pytest.mark.parametrize("size", [1, 3, 12])
def test_action_blocks_match_full_temperature_logps_and_gradients(ppo, size):
    actor, control = _model(721), _model(721)
    critic = ActorCritic(actor, "cpu") if ppo else None
    full_critic = ActorCritic(control, "cpu") if ppo else None
    if ppo:
        for net in (critic, full_critic):
            torch.nn.init.constant_(net.critic.weight, .075)
    rows = action_rows(TRAJECTORY)
    (_, staged), = batches([(None, trajectory_plan(rows))], "cpu")
    widths, calls = [], []
    actor.lm_head.register_forward_pre_hook(lambda _, xs: widths.append(xs[0].shape[-2]))
    actor.register_forward_pre_hook(lambda _, xs: calls.append(xs[0].tolist()))
    opts = dict(temperature=.67, actor_critic=critic, chunk_size=size)
    expected = token_logps(control, TRAJECTORY, "cpu", actor_critic=full_critic, temperature=.67)
    blocks = [min(size, 4 - start) for start in range(0, 4, size)]
    with torch.no_grad():
        old = token_logps(actor, rows, "cpu", **opts)
    assert widths == blocks
    actual = token_logps(actor, staged, "cpu", **opts)
    assert widths == blocks * 2
    torch.testing.assert_close(old, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def objective(output):
        logps, values = output if ppo else (output, None)
        weights = logps.new_tensor([.1, .5, -.3, 1.2])
        loss = (logps * weights).sum()
        return loss if values is None else loss + (values - weights).square().mean()

    objective(actual).backward()
    objective(expected).backward()
    assert len(widths) > 2 * len(blocks) and max(widths) <= size
    assert calls == [[TRAJECTORY[0]]] * 2
    trained, dense = (critic, full_critic) if ppo else (actor, control)
    for a, b in zip(trained.parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="action positions"):
        token_logps(actor, TRAJECTORY, "cpu", **opts)


def test_group_chunking_uses_original_group_size_and_ignores_zero_advantage():
    actor, control = _model(372), _model(372)
    group = [(TRAJECTORY, .75), (([1, 2], [-100, 6]), -.25), (TRAJECTORY, 0.)]
    backward_group(control, group, "cpu", .5)
    backward_group(actor, group, "cpu", .5, chunk_size=3)
    for a, b in zip(actor.parameters(), control.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="action"):
        backward_group(actor, [(([1], [-100]), 1.)], "cpu", 1., chunk_size=2)


def test_active_policy_preserves_full_context_and_group_denominator():
    model = _model(3)
    seq = TRAJECTORY
    group = [(seq, .75), (([1, 2], [-100, 6]), -.25), (seq, 0.)]
    backward_group(model, group, "cpu", .5)
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    rows = []
    model.lm_head.register_forward_pre_hook(lambda _, xs: rows.append(xs[0].size(-2)))
    backward_group(model, group, "cpu", .5, active_only=True)
    assert rows == [4, 1]
    torch.testing.assert_close([p.grad for p in model.parameters()], grads, rtol=2e-5, atol=2e-6)
    assert model.lm_head.weight.grad.norm() > 0
    with pytest.raises(ValueError, match="action"):
        backward_group(model, [(([1], [-100]), 1.)], "cpu", 1., active_only=True)


@pytest.mark.parametrize("ppo", [False, True])
def test_old_reference_and_prefetched_actions_share_label_order(ppo):
    actor = _model(7)
    critic = ActorCritic(actor, "cpu") if ppo else None
    if critic is not None:
        torch.nn.init.constant_(critic.critic.weight, .125)
    packed = action_rows(TRAJECTORY)
    assert packed[1:] == ([3, 4, 7, 8], [1, 2, 5, 6])
    opts = dict(actor_critic=critic, temperature=.7)
    with torch.no_grad():
        dense = token_logps(actor, TRAJECTORY, "cpu", **opts)
        old = token_logps(actor, packed, "cpu", **opts)
    (_, tensors), = batches([(None, trajectory_plan(packed))], "cpu")
    current = token_logps(actor, tensors, "cpu", **opts)
    torch.testing.assert_close(old, dense)
    torch.testing.assert_close(current, dense)
    (sum(t.sum() for t in current) if ppo else current.sum()).backward()
    assert actor.lm_head.weight.grad.norm() > 0
    if ppo:
        assert critic.critic.bias.grad.item() == 4


class _Scores:
    def __init__(self):
        self.widths = []
        self.inputs = []

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, *, logits_mode="all", **kw):
        self.inputs.append((x.shape, kw))
        states = F.one_hot(x, 5).float()
        states[x == 0] = torch.nan
        return states if logits_mode == "hidden" else self._project_logits(states)

    def _project_logits(self, states):
        self.widths.append(states.numel() // 5)
        return states


@pytest.mark.parametrize("size", [1, 4, 32])
@pytest.mark.parametrize("detailed", [False, True])
def test_chunked_sft_preserves_regions_content_and_eos(size, detailed):
    model = _Scores()
    x = torch.tensor([[0, 1], [1, 3], [2, 4], [4, 0]]).T
    y = torch.tensor([[-1, 2], [1, 3], [2, 4], [4, -1]]).T
    docs = torch.tensor([[0, 0, 0, 0], [1, 1, 1, -1]])
    regions = torch.full_like(y, REGION_IDS["answer"])
    regions[y == -1] = REGION_IDS["ignore"]
    regions[y == 4] = REGION_IDS["end"]
    profile = [dict(task="short", batch=i, start=0, end=end, agent=None, cropped=False,
                    regions=regions[i, :end].tolist()) for i, end in enumerate((4, 3))]
    batch = (x, y, ((0, 0, 3), (1, 1, 3)), docs, regions.eq(REGION_IDS["answer"]), regions)
    if detailed:
        batch += (profile,)
    args = (model, [batch], 2, torch.tensor([0, 1, 1, 2, 0]), 4)
    opts = dict(isolate_conversations=True, content_accuracy=detailed, task_diagnostics=detailed,
                region_weights=resolve_region_weights("token_weighted", answer_weight=2.))
    dense = evaluate_sft_metrics(*args, **opts)
    model.widths.clear()
    result = evaluate_sft_metrics(*args, eval_chunk_size=size, **opts)
    assert result == dense
    assert sum(model.widths) == 6 and max(model.widths) <= size
    assert len(model.inputs) == 2 and model.inputs[-1][1]["document_ids"] is docs
    assert "reset_document_positions" not in model.inputs[-1][1]
    assert result["assistant_end_count"] == 2 and result["answer_target_count"] == 4


def test_chunked_sft_rejects_invalid_size_and_nonfinite_tail():
    batch = (torch.tensor([[1, 2, 0]]), torch.tensor([[1, 2, 4]]), None)
    args = (_Scores(), [batch], 1, torch.ones(5, dtype=torch.long), 4)
    with pytest.raises(ValueError, match="nonnegative"):
        evaluate_sft_metrics(*args, eval_chunk_size=-1)
    with pytest.raises(ValueError, match="NaN or Inf"):
        evaluate_sft_metrics(*args, eval_chunk_size=2)


@pytest.mark.parametrize("problem", ["missing", "count", "shape", "dtype", "nonfinite", "swapped"])
def test_cpu_adamw_master_preflight_before_any_copy(problem):
    params = [torch.nn.Parameter(torch.full((2,), v, dtype=torch.bfloat16)) for v in (1., 2.)]
    opt = CPUAdamW(params, .01)
    state = deepcopy(opt.state_dict())
    masters = state["fp32_masters"]
    masters[0].add_(.001)  # still rounds to 1, detects premature copy on failure
    if problem == "missing":
        state.pop("fp32_masters")
    elif problem == "count":
        masters.pop()
    elif problem == "shape":
        masters[1] = masters[1][:1]
    elif problem == "dtype":
        masters[1] = masters[1].half()
    elif problem == "nonfinite":
        masters[1][0] = torch.inf
    else:
        masters.reverse()
    initial = deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="CPUAdamW"):
        opt.load_state_dict(state)
    torch.testing.assert_close(opt.state_dict(), initial, rtol=0, atol=0)
    assert ("fp32_masters" in state) == (problem != "missing")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_adamw_repeated_load_and_next_update(dtype):
    p = torch.nn.Parameter(torch.tensor([1., 2.], dtype=dtype))
    source = CPUAdamW([p], .001)
    p.grad = torch.ones_like(p)
    source.step()
    state = deepcopy(source.state_dict())
    q = torch.nn.Parameter(torch.zeros_like(p))
    target = CPUAdamW([q], .001)
    with torch.no_grad():
        q.copy_(p)
    target.load_state_dict(state)
    target.load_state_dict(state)
    assert ("fp32_masters" in state) == (dtype != torch.float32)
    p.grad = q.grad = torch.tensor([.5, -.1], dtype=dtype)
    source.step()
    target.step()
    torch.testing.assert_close(target.masters, source.masters, rtol=0, atol=0)
    torch.testing.assert_close(q, p, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_continual_rejection_restores_host_weights_moments_and_gradients(dtype):
    model = torch.nn.Linear(2, 1, bias=False, dtype=dtype)
    model.weight.detach().fill_(1.)
    opt = CPUAdamW(model.parameters(), .001)
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    saved = deepcopy(opt.state_dict())
    before = model.weight.detach().clone()
    masters = deepcopy(opt.masters)
    guard = SimpleNamespace(model=model, retries=1, decay=.5, evaluate=lambda: {},
                            compare=lambda _: (["forced rejection"], {}))
    with pytest.raises(RuntimeError, match="retry limit"):
        Continual.step(guard, opt)
    torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
    torch.testing.assert_close(opt.masters, masters, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), saved, rtol=0, atol=0)
    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))


@pytest.mark.parametrize("scores", [(2., 2., 1.), (1., 2., 2.), (2., float("nan"), 1.), (2., 1., -torch.inf)])
def test_student_candidates_keep_first_maximum_and_reject_bad_scores(monkeypatch, scores):
    args = SimpleNamespace(student_candidates=3, self_distill=False, teacher_route=None,
                           online_max_tokens=8, online_attempts=2)
    tokenizer = SimpleNamespace(encode_special=lambda _: 9)
    replies = iter(range(3))
    monkeypatch.setattr("scripts.online_pair.sample_reply", lambda *a, **k: next(replies))
    calls = []

    def score(i):
        assert not torch.is_grad_enabled()
        calls.append(i)
        return torch.tensor(scores[i]), None

    inputs = (None, tokenizer, (([1, 9], [-100, 2]),), 12, None, args, score)
    if torch.isfinite(torch.tensor(scores)).all():
        assert sample_candidates(*inputs) == scores.index(max(scores))
    else:
        with pytest.raises(ValueError, match="Nonfinite distillation candidate"):
            sample_candidates(*inputs)
    assert calls == [0, 1, 2]


def _rank_failure_worker(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        model = _Scores()
        model.expert_parallel = True
        seq = torch.tensor([[1, 2]])
        batch = (seq, seq, None)
        for other in ([], [(seq, torch.full_like(seq, -1), None)]):
            with pytest.raises(ValueError, match="expert-parallel"):
                evaluate_sft_metrics(model, [batch] if rank == 0 else other, 1,
                                     torch.ones(5, dtype=torch.long), 4, eval_chunk_size=1)
        assert not model.inputs
        model.expert_parallel = False
        result = evaluate_sft_metrics(model, [batch] if rank == 0 else [], 1,
                                      torch.ones(5, dtype=torch.long), 4, eval_chunk_size=1)
        assert result["valid_targets"] == 2
        opt = CPUAdamW([torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))], .001)
        state = opt.state_dict()
        if rank:
            state.pop("fp32_masters")
        with pytest.raises(ValueError, match="rank 1.*CPUAdamW"):
            with optimizer_restore_guard("Stage"):
                opt.load_state_dict(state)
    finally:
        dist.destroy_process_group()


def test_rank_failures_are_shared_before_next_forward(tmp_path):
    torch.multiprocessing.spawn(_rank_failure_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
