"""Top-K KD must retain the full student denominator and release small-K teacher rows."""
import math
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nanochat.training_routes.agent_examples import StageExample
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.teachers import TeacherMixture


class _Table(torch.nn.Module):
    """Expose row identities and the lifetime of the projected output."""

    def __init__(self, scores):
        super().__init__()
        self.config = SimpleNamespace(sequence_len=32)
        self.scores = torch.nn.Parameter(scores)

    def forward(self, x, *, logits_mode):
        assert logits_mode == "hidden"
        return x.unsqueeze(-1)

    def _project_logits(self, states):
        result = self.scores.index_select(0, states.squeeze(-1))
        self.last_output = weakref.ref(result)
        return result


def _options(k, weight=1.):
    return SimpleNamespace(kd_active_only=True, kd_loss="topk", teacher_top_k=k,
                           soft_weight=weight, temperature=1.5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("route", [(0,), (2, 0, 1), (1, 2)])
def test_mixture_preserves_teacher_storage_and_route_order(dtype, route):
    class Fixed(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self.config = SimpleNamespace(sequence_len=8)
            self.scores = torch.nn.Parameter(values)

        def forward(self, x):
            return self.scores

    weights = [4., 1e-20, .75]
    original = [torch.linspace(-8, 5, 48).view(1, 2, 24).roll(i, -1).to(dtype) for i in range(3)]
    teachers = [(Fixed(values.clone()), weight) for values, weight in zip(original, weights, strict=True)]
    temperature = 1.25
    mixture = TeacherMixture(teachers, temperature, {"task": route})
    log_total = math.log(math.fsum(weights[i] for i in route))
    expected = None
    for i in route:
        item = (original[i].float() / temperature).log_softmax(-1) + (math.log(weights[i]) - log_total)
        expected = item if expected is None else torch.logaddexp(expected, item)
    for _ in range(2):
        result = mixture(torch.tensor([[1, 2]]), task="task")
        torch.testing.assert_close(result, expected * temperature)
        assert not result.requires_grad
        result.zero_()
    for (teacher, _), source in zip(teachers, original, strict=True):
        torch.testing.assert_close(teacher.scores, source, rtol=0, atol=0)


def _reference(student, teacher, labels, args):
    # Dense, pre-optimization equation. Keep this independent of the KD helpers.
    p = F.log_softmax(student.float() / args.temperature, dim=-1)
    q = F.log_softmax(teacher.detach().float() / args.temperature, dim=-1)
    values, ids = q.topk(args.teacher_top_k)
    kl = F.kl_div(p.gather(-1, ids), values.log_softmax(-1), reduction="batchmean", log_target=True)
    soft = kl * args.temperature**2
    if args.soft_weight == 1:
        return soft
    return args.soft_weight * soft + (1 - args.soft_weight) * F.cross_entropy(student.float(), labels)


@pytest.mark.parametrize("dtype,k,compact", [
    (torch.float32, 1, True), (torch.float32, 7, True), (torch.float32, 8, False),
    (torch.bfloat16, 3, True), (torch.bfloat16, 4, False), (torch.float32, 24, False),
])
def test_topk_teacher_lifetime_and_student_tail_gradient(dtype, k, compact):
    args = _options(k)
    student = _Table(torch.linspace(-1., 1., 96).view(4, 24))
    teacher = _Table(torch.zeros(4, 24, dtype=dtype))  # tied cutoff
    with torch.no_grad():
        teacher.scores[1].fill_(torch.nan)  # ignored position
    alive = []
    student.register_forward_pre_hook(lambda *_: alive.append(teacher.last_output() is not None))
    example = [([0, 1, 2, 3], [1, -100, 2, 3])]
    loss, _ = make_objective("distill", student, teacher, args, "cpu")(example)
    assert alive == [not compact]
    expected_scores = student.scores.detach().clone().requires_grad_()
    rows = torch.tensor([0, 2, 3])
    expected = _reference(expected_scores[rows], teacher.scores[rows], torch.tensor([1, 2, 3]), args)
    torch.testing.assert_close(loss, expected)
    expected.backward()
    loss.backward()
    torch.testing.assert_close(student.scores.grad, expected_scores.grad)
    assert teacher.scores.grad is None and not student.scores.grad[1].any()
    if k == 1:
        # A softmax over only the selected item would give zero gradient.
        assert student.scores.grad[rows].ne(0).all()
    torch.optim.SGD(student.parameters(), lr=.1).step()
    torch.testing.assert_close(student.scores, expected_scores.detach() - .1 * expected_scores.grad)


def test_topk_follows_mixture_and_preserves_hard_targets():
    args = _options(2, weight=.45)
    student = _Table(torch.zeros(3, 24))
    scores = torch.zeros(3, 24)
    scores[:, 0], scores[:, 1], scores[:, 2] = 5., 4., 3.
    a, b = _Table(scores), _Table(scores.flip(-1))
    mixture = TeacherMixture([(a, 1.), (b, 1.)], args.temperature)
    ids, targets = [0, 1, 2], [-100, 7, 8]
    prepared = [(torch.tensor([ids]), torch.tensor([targets]))]
    loss, _ = make_objective("cpt", student, mixture, args, "cpu")([(ids, targets)], prepared)
    dense = mixture(prepared[0][0], positions=torch.tensor([1, 2]))
    expected_scores = student.scores.detach().clone().requires_grad_()
    expected = _reference(expected_scores[1:], dense, torch.tensor([7, 8]), args)
    torch.testing.assert_close(loss, expected)
    expected.backward()
    loss.backward()
    torch.testing.assert_close(student.scores.grad, expected_scores.grad)
    assert a.scores.grad is None and b.scores.grad is None


def test_topk_self_distillation_aligns_teacher_prefix_before_selection():
    args = _options(2)
    args.self_distill = "sdft"
    student = _Table(torch.linspace(-1., 1., 96).view(4, 24))
    teacher = _Table(torch.eye(8, 24) * 4.)
    example = StageExample((([0, 1, 2, 3], [-100, 5, 6, 7]),),
                           {"teacher_prefix": [4, 5, 6, 7], "student_prefix_len": 2})
    loss, _ = make_objective("distill", student, teacher, args, "cpu")(example)
    # The first prediction comes from the last teacher-prefix token.
    expected = _reference(student.scores[1:], teacher.scores[[7, 2, 3]], torch.tensor([5, 6, 7]), args)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("invalid", [torch.nan, torch.inf])
def test_topk_invalid_supervised_teacher_still_propagates(invalid):
    scores = torch.zeros(2, 24)
    scores[1, -1] = invalid
    objective = make_objective("distill", _Table(torch.zeros_like(scores)), _Table(scores), _options(1), "cpu")
    loss, _ = objective([([0, 1], [-100, 3])])
    assert not torch.isfinite(loss)
    with pytest.raises(ValueError, match="no supervised targets"):
        objective([([0], [-100])])
