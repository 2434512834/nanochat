import pytest
import torch
import torch.nn.functional as F

from nanochat.model.gpt_loss import LossOptions, compute_language_model_loss


@pytest.mark.parametrize(
    "implementation",
    ["full", "chunked", "valid_only", "chunked_valid_only",
     "chunked_global", "chunked_valid_only_global"],
)
@pytest.mark.parametrize("z_loss_coeff", [0.0, 0.01])
@pytest.mark.parametrize("zero_weight", [False, True])
def test_ignored_nonfinite_hidden_does_not_contaminate_lm_head_gradients(
    implementation, z_loss_coeff, zero_weight,
):
    hidden = torch.tensor([[[1., -2.], [float("nan"), float("inf")], [.5, 1.]]], requires_grad=True)
    weight = torch.tensor([[.2, -.1], [.5, .6], [-.2, .4]], requires_grad=True)
    targets = torch.tensor([[0, 1 if zero_weight else -1, 2]])
    weights = torch.tensor([[1., 0., 1.]]) if zero_weight else None
    options = LossOptions(implementation=implementation, chunk_size=2, z_loss_coeff=z_loss_coeff)

    def project(activations, *, upcast):
        return torch.nn.functional.linear(activations, weight)

    actual = compute_language_model_loss(
        project, hidden, targets, options, training=True, token_weights=weights,
    )
    reference = compute_language_model_loss(
        project, hidden[:, [0, 2]], targets[:, [0, 2]], options, training=True,
    )
    torch.testing.assert_close(actual, reference)
    for gradient, expected in zip(
        torch.autograd.grad(actual, (hidden, weight)),
        torch.autograd.grad(reference, (hidden, weight)),
        strict=True,
    ):
        torch.testing.assert_close(gradient, expected)


class ToyProjector:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, hidden, *, upcast=False):
        logits = hidden @ self.weight
        return logits.float() if upcast else logits


@pytest.mark.parametrize("implementation", ["valid_only", "chunked_valid_only"])
@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_masked_loss_reuses_supervised_indices(implementation, reduction):
    rng = torch.Generator().manual_seed(42)
    hidden = torch.randn(1, 7, 3, generator=rng, requires_grad=True)
    weight = torch.randn(3, 11, generator=rng, requires_grad=True)
    targets = torch.tensor([[2, -1, 4, 7, 9, 3, 0]])
    loss_mask = torch.tensor([[True, True, False, True, True, True, True]])
    token_weights = torch.tensor([[0.5, 1, 1, 0.25, 0, 2, 1.5]])
    kwargs = dict(z_loss_coeff=0.01, label_smoothing=0.1, reduction=reduction, chunk_size=2)
    inputs = dict(training=True, loss_mask=loss_mask, token_weights=token_weights)
    reference = compute_language_model_loss(
        ToyProjector(weight), hidden, targets, LossOptions(**kwargs), **inputs,
    )
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        actual = compute_language_model_loss(
            ToyProjector(weight), hidden, targets,
            LossOptions(implementation=implementation, **kwargs), **inputs,
        )
    gathers = sum(entry.count for entry in trace.key_averages() if entry.key == "aten::nonzero")
    assert gathers == 1
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (hidden, weight)),
        torch.autograd.grad(reference.sum(), (hidden, weight)),
    )


def test_liger_compacts_rows_once_and_keeps_empty_gradients_connected():
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    weight = torch.randn(8, 4, requires_grad=True)
    targets = torch.full((1, 3), -1)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        loss = compute_language_model_loss(
            ToyProjector(weight.T), hidden, targets, LossOptions(implementation="liger_fused"),
            training=True, linear_weight=weight,
        )
    assert sum(entry.count for entry in profile.key_averages() if entry.key == "aten::nonzero") == 1
    assert loss.item() == 0
    for grad in torch.autograd.grad(loss, (hidden, weight)):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_unweighted_chunked_loss_keeps_fixed_shape(reduction):
    hidden = torch.randn(1, 5, 3, requires_grad=True)
    weight = torch.randn(3, 7, requires_grad=True)
    targets = torch.tensor([[1, -1, -1, 3, 5]])
    loss_mask = torch.tensor([[True, True, True, False, True]])
    project = ToyProjector(weight)
    expected = compute_language_model_loss(
        project, hidden, targets, LossOptions(reduction=reduction),
        training=True, loss_mask=loss_mask,
    )
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = compute_language_model_loss(
            project, hidden, targets,
            LossOptions(implementation="chunked", reduction=reduction, chunk_size=2),
            training=True, loss_mask=loss_mask,
        )
    assert "aten::nonzero" not in {event.key for event in profile.key_averages()}
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), (hidden, weight))
    expected_grads = torch.autograd.grad(expected.sum(), (hidden, weight))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_full_and_chunked_loss_match_with_mask_and_weights():
    torch.manual_seed(123)
    hidden = torch.randn(2, 4, 3)
    weight = torch.randn(3, 7)
    targets = torch.tensor([[1, -100, -1, 3], [4, 5, -100, 0]])
    loss_mask = torch.tensor([[True, False, True, True], [True, True, False, True]])
    token_weights = torch.tensor([[1.0, 9.0, 1.0, 0.5], [2.0, 1.5, 3.0, 1.0]])
    projector = ToyProjector(weight)

    full = compute_language_model_loss(
        projector,
        hidden,
        targets,
        LossOptions(implementation="full"),
        training=True,
        loss_mask=loss_mask,
        token_weights=token_weights,
    )
    chunked = compute_language_model_loss(
        projector,
        hidden,
        targets,
        LossOptions(implementation="chunked", chunk_size=3),
        training=True,
        loss_mask=loss_mask,
        token_weights=token_weights,
    )

    torch.testing.assert_close(full, chunked)


def test_loss_options_default_to_full_baseline():
    assert LossOptions().implementation == "full"


@pytest.mark.parametrize("implementation", ["chunked_global", "chunked_valid_only_global"])
@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_chunked_global_uses_the_full_token_reduction_order(implementation, reduction):
    hidden = torch.zeros((1, 65, 2))
    targets = torch.zeros((1, 65), dtype=torch.long)
    token_weights = None
    hidden[0, 0, 1] = 2**24
    if reduction == "mean":
        hidden[0, 0, 1] = 1.5
        token_weights = torch.ones_like(targets, dtype=torch.float32)
        token_weights[0, 0] = 2**24

    def project(activations, *, upcast):
        return activations.float() if upcast else activations

    expected = compute_language_model_loss(
        project, hidden, targets, LossOptions(reduction=reduction), training=False,
        token_weights=token_weights,
    )
    actual = compute_language_model_loss(
        project, hidden, targets,
        LossOptions(implementation=implementation, reduction=reduction, chunk_size=1),
        training=False, token_weights=token_weights,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("implementation", [
    "full", "valid_only", "chunked", "chunked_valid_only",
    "chunked_global", "chunked_valid_only_global",
])
def test_weighted_mean_uses_fractional_total_weight(implementation):
    hidden = torch.tensor([[[1.0, 0.0]]])
    weight = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    targets = torch.tensor([[0]])
    loss = compute_language_model_loss(
        ToyProjector(weight), hidden, targets, LossOptions(implementation=implementation),
        training=False, token_weights=torch.tensor([[0.2]]),
    )
    torch.testing.assert_close(loss, F.cross_entropy(torch.tensor([[1.0, 2.0]]), targets.flatten()))


@pytest.mark.parametrize("implementation", ["chunked_valid_only", "chunked_valid_only_global"])
def test_empty_chunked_valid_only_loss_remains_differentiable(implementation):
    hidden = torch.ones(1, 2, 2, requires_grad=True)
    weight = torch.ones(2, 3, requires_grad=True)
    loss = compute_language_model_loss(
        ToyProjector(weight), hidden, torch.full((1, 2), -1, dtype=torch.long),
        LossOptions(implementation=implementation), training=True,
    )
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_empty_liger_loss_remains_differentiable():
    hidden = torch.ones(1, 2, 2, requires_grad=True)
    weight = torch.ones(3, 2, requires_grad=True)
    loss = compute_language_model_loss(
        None,
        hidden,
        torch.full((1, 2), -1, dtype=torch.long),
        LossOptions(implementation="liger_fused"),
        training=True,
        linear_weight=weight,
    )
    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_weighted_loss_matches_manual_cross_entropy():
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    weight = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]])
    targets = torch.tensor([[0, 1, 2]])
    token_weights = torch.tensor([[1.0, 2.0, 0.5]])
    projector = ToyProjector(weight)

    loss = compute_language_model_loss(
        projector,
        hidden,
        targets,
        LossOptions(implementation="full"),
        training=False,
        token_weights=token_weights,
    )

    logits = (hidden.reshape(-1, 2) @ weight).float()
    per_token = F.cross_entropy(logits, targets.reshape(-1), reduction="none")
    expected = (per_token * token_weights.reshape(-1)).sum() / token_weights.sum()
    torch.testing.assert_close(loss, expected)


def test_empty_valid_loss_returns_zero():
    hidden = torch.randn(1, 3, 2)
    weight = torch.randn(2, 5)
    targets = torch.full((1, 3), -1, dtype=torch.long)

    loss = compute_language_model_loss(
        ToyProjector(weight),
        hidden,
        targets,
        LossOptions(implementation="chunked", chunk_size=2),
        training=True,
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_loss_mask_excludes_boundary_targets():
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    weight = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]])
    targets = torch.tensor([[0, 1, 2]])
    loss_mask = torch.tensor([[True, False, True]])

    loss = compute_language_model_loss(
        ToyProjector(weight),
        hidden,
        targets,
        LossOptions(implementation="chunked", chunk_size=2),
        training=True,
        loss_mask=loss_mask,
    )

    logits = (hidden.reshape(-1, 2) @ weight).float()
    per_token = F.cross_entropy(logits, targets.reshape(-1), reduction="none")
    expected = (per_token[0] + per_token[2]) / 2
    torch.testing.assert_close(loss, expected)


def test_loss_mask_must_be_bool():
    hidden = torch.randn(1, 3, 2)
    weight = torch.randn(2, 5)
    targets = torch.tensor([[0, 1, 2]])
    loss_mask = torch.tensor([[1, 0, -1]], dtype=torch.int64)

    with pytest.raises(TypeError, match="loss_mask must have dtype torch.bool"):
        compute_language_model_loss(
            ToyProjector(weight),
            hidden,
            targets,
            LossOptions(implementation="full"),
            training=False,
            loss_mask=loss_mask,
        )


def test_token_weights_must_be_finite_and_nonnegative():
    hidden = torch.randn(1, 2, 2)
    weight = torch.randn(2, 5)
    targets = torch.tensor([[0, 1]])
    token_weights = torch.tensor([[1.0, -1.0]])

    with pytest.raises(ValueError, match="token_weights must be finite and non-negative"):
        compute_language_model_loss(
            ToyProjector(weight),
            hidden,
            targets,
            LossOptions(implementation="full"),
            training=False,
            token_weights=token_weights,
        )


def test_z_loss_clamp_limits_regularizer():
    hidden = torch.tensor([[[100.0, 0.0]]])
    weight = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    targets = torch.tensor([[0]])

    loss = compute_language_model_loss(
        ToyProjector(weight),
        hidden,
        targets,
        LossOptions(
            implementation="full",
            z_loss_coeff=1.0,
            z_loss_clamp=2.0,
        ),
        training=False,
    )

    logits = (hidden.reshape(-1, 2) @ weight).float()
    ce = F.cross_entropy(logits, targets.reshape(-1), reduction="mean")
    z = logits.logsumexp(dim=-1)
    transition = torch.tensor(2.0)
    expected_z = torch.where(
        z.abs() <= transition,
        z.square(),
        2.0 * transition * z.abs() - transition.square(),
    )
    torch.testing.assert_close(loss, ce + expected_z.mean())


def test_bounded_z_loss_keeps_extreme_logit_gradient():
    hidden = torch.tensor([[[25.0, 0.0]]])
    weight = torch.tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=True)
    targets = torch.tensor([[0]])

    loss = compute_language_model_loss(
        ToyProjector(weight),
        hidden,
        targets,
        LossOptions(
            implementation="full",
            z_loss_coeff=1.0,
            z_loss_clamp=2.0,
        ),
        training=True,
    )
    loss.backward()

    assert weight.grad is not None
    assert torch.isfinite(weight.grad).all()
    assert weight.grad[0].abs().sum() > 0


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA"
    )),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_z_loss_avoids_overflow_before_applying_coefficient(device, dtype):
    hidden = torch.ones((1, 1, 1), device=device, dtype=dtype, requires_grad=True)
    weight = torch.tensor([[3e38], [0.0]], device=device, requires_grad=True)
    bias = torch.zeros(2, device=device, requires_grad=True)
    targets = torch.zeros((1, 1), device=device, dtype=torch.long)
    coefficient, clamp = 0.001, 32.0

    def project(x, *, upcast):
        return F.linear(x, weight.to(dtype), bias.to(dtype)).float()

    loss = compute_language_model_loss(
        project, hidden, targets,
        LossOptions(z_loss_coeff=coefficient, z_loss_clamp=clamp),
        training=True,
    )
    loss.backward()
    high_logit = weight.detach().to(dtype)[0, 0].item()
    slope = 2 * coefficient * clamp
    assert loss.item() == pytest.approx(coefficient * clamp * (2 * high_logit - clamp), rel=1e-6)
    assert hidden.grad.item() == pytest.approx(slope * high_logit, rel=0.01)
    assert weight.grad[:, 0].tolist() == pytest.approx([slope, 0.0], rel=0.01)
    assert bias.grad.tolist() == pytest.approx([slope, 0.0], rel=0.01)


def test_weighted_z_loss_preserves_a_representable_tail_with_tiny_scales():
    hidden = torch.tensor([[[3e38, 0.0]]])
    targets = torch.zeros((1, 1), dtype=torch.long)
    clamp, coefficient = 1e-20, 1e-30
    loss = compute_language_model_loss(
        lambda x, *, upcast: x, hidden, targets,
        LossOptions(z_loss_coeff=coefficient, z_loss_clamp=clamp), training=False,
    )
    expected = coefficient * clamp * (2 * hidden[0, 0, 0].item() - clamp)
    assert loss.item() == pytest.approx(expected, rel=1e-6, abs=0)


def test_sum_reduction_supports_global_token_normalization():
    hidden = torch.randn(1, 4, 2)
    weight = torch.randn(2, 6)
    targets = torch.tensor([[0, 1, 2, 3]])
    projector = ToyProjector(weight)

    loss_sum = compute_language_model_loss(
        projector,
        hidden,
        targets,
        LossOptions(implementation="chunked", reduction="sum", chunk_size=2),
        training=True,
    )
    loss_mean = compute_language_model_loss(
        projector,
        hidden,
        targets,
        LossOptions(implementation="full", reduction="mean"),
        training=False,
    )

    torch.testing.assert_close(loss_sum / targets.numel(), loss_mean)


def test_sum_reduction_applies_token_weights():
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    weight = torch.tensor([[2.0, -1.0, 0.5], [0.0, 3.0, 1.0]])
    targets = torch.tensor([[0, 1]])
    token_weights = torch.tensor([[0.25, 2.0]])

    loss_sum = compute_language_model_loss(
        ToyProjector(weight),
        hidden,
        targets,
        LossOptions(implementation="chunked", reduction="sum", chunk_size=1),
        training=True,
        token_weights=token_weights,
    )

    logits = (hidden.reshape(-1, 2) @ weight).float()
    per_token = F.cross_entropy(logits, targets.reshape(-1), reduction="none")
    expected = (per_token * token_weights.reshape(-1)).sum()
    torch.testing.assert_close(loss_sum, expected)


@pytest.mark.parametrize("implementation", [
    "full", "chunked", "valid_only", "chunked_valid_only", "liger_fused",
    "chunked_global", "chunked_valid_only_global",
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_loss_and_gradients_match_native_cross_entropy(implementation, dtype):
    hidden = torch.tensor([[[1., 2.], [.5, -3.], [-1., 2.], [2., .5]]], dtype=dtype)
    weight = torch.tensor([[80., -10.], [-20., 5.], [.25, .5]], dtype=dtype)
    bias = torch.tensor([.5, -.25, 1.], dtype=dtype)
    targets = torch.tensor([[2, -1, 0, 1]])
    weights = torch.tensor([[.125, 2., 0., 3.]])

    def run(reference):
        h, w, b = [tensor.clone().requires_grad_() for tensor in (hidden, weight, bias)]
        if reference:
            logits = F.linear(h[0, [0, 3]], w, b).float()
            cross_entropy = F.cross_entropy(logits, targets[0, [0, 3]], reduction="none")
            valid_weights = weights[0, [0, 3]]
            loss = (cross_entropy * valid_weights).sum() / valid_weights.sum()
        else:
            def project(values, *, upcast):
                return F.linear(values, w, b).float()

            loss = compute_language_model_loss(
                project, h, targets, LossOptions(implementation=implementation, chunk_size=2),
                training=True, token_weights=weights,
            )
        return (loss, *torch.autograd.grad(loss, (h, w, b)))

    actual = run(False)
    for tensor in actual:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(actual, run(True))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("weighted", [False, True])
def test_liger_loss_matches_native_cuda_gradients(reduction, weighted):
    pytest.importorskip("liger_kernel")
    torch.manual_seed(42)
    hidden = torch.randn(1, 4, 16, device="cuda")
    weight = torch.randn(32, 16, device="cuda")
    targets = torch.tensor([[0, 1, -1, 2]], device="cuda")
    weights = torch.tensor([[0.125, 2., 0., 3.]], device="cuda")

    def run(implementation):
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()
        loss = compute_language_model_loss(
            lambda value, *, upcast: F.linear(value, w), h, targets,
            LossOptions(implementation=implementation, reduction=reduction, chunk_size=2),
            training=True, linear_weight=w, token_weights=weights if weighted else None,
        )
        objective = (loss * weights.flatten()).sum() if reduction == "none" else loss
        return loss, *torch.autograd.grad(objective, (h, w))

    torch.testing.assert_close(run("liger_fused"), run("full"), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("implementation", ["full", "chunked_global"])
def test_compiled_loss_keeps_fixed_shape_with_varying_supervision(reduction, implementation):
    options = LossOptions(
        implementation=implementation, chunk_size=2, reduction=reduction, label_smoothing=0.1,
    )
    targets = torch.tensor([[0, -1, 1, 2]])
    inputs = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2) / 4
    initial_weight = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 3

    def loss(hidden, weight, mask):
        return compute_language_model_loss(
            ToyProjector(weight), hidden, targets, options, training=True, loss_mask=mask,
        )

    compiled = torch.compile(loss, backend="eager", fullgraph=True)
    for mask in (torch.tensor([[True, True, False, True]]), torch.zeros_like(targets, dtype=torch.bool)):
        eager_hidden = inputs.clone().requires_grad_()
        eager_weight = initial_weight.clone().requires_grad_()
        compiled_hidden = inputs.clone().requires_grad_()
        compiled_weight = initial_weight.clone().requires_grad_()
        expected = loss(eager_hidden, eager_weight, mask)
        actual = compiled(compiled_hidden, compiled_weight, mask)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(compiled_hidden.grad, eager_hidden.grad)
        torch.testing.assert_close(compiled_weight.grad, eager_weight.grad)
