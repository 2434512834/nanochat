from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nanochat.common import resolve_precision_policy
from nanochat.cpu_profiles.hardware import Host, detect, parse_cpu_list
from nanochat.cpu_profiles.probes import attention_probe
from nanochat.cpu_profiles.runtime import admit_native_bf16, select, validate_resume
from nanochat.flash_attention import SDPA, flash_attn_func


HOST = Host("x86_64", "fixture", "fixture", ("avx2",), tuple(range(6)),
            ((0, 3), (1, 4), (2, 5)), ((0, tuple(range(6))),), 4.5, tuple(range(6)), None, 2**30)


def options(**overrides):
    return SimpleNamespace(**({"cpu_profile": "optimized", "cpu_threads": None, "cpu_interop_threads": None,
                              "cpu_numa": None, "cpu_compile": None, "cpu_attention": None,
                              "cpu_data_parallel": False, "cpu_memory_mib": None} | overrides))


def test_topology_and_nested_cgroup_limit(tmp_path):
    group = tmp_path / "cgroup"
    leaf = group / "parent" / "leaf"
    leaf.mkdir(parents=True)
    (group / "cpu.max").write_text("400000 100000")
    (leaf.parent / "cpu.max").write_text("250000 100000")
    (leaf / "cpu.max").write_text("max 100000")
    (leaf / "cpuset.cpus.effective").write_text("0-1")
    (leaf.parent / "memory.max").write_text("10000000")
    (leaf.parent / "memory.current").write_text("3000000")
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/parent/leaf")
    (proc / "cpuinfo").write_text("processor: 0\nflags: avx2 avx512_bf16\n\nprocessor: 1\nflags: avx2\n")
    host = detect(proc=proc, sys=tmp_path, cgroup=group, affinity=range(8))
    assert host.affinity == parse_cpu_list("0-1")
    assert host.features == ("avx2",)
    assert host.quota_cores == 2.5 and host.thread_budget == 2
    assert host.memory_limit_bytes == 10000000 and host.available_bytes == 7000000


def test_plan_only_admits_replay_with_same_cpu_strategy():
    env = {"LOCAL_WORLD_SIZE": "2", "WORLD_SIZE": "2", "LOCAL_RANK": "0"}
    execution = select(options(cpu_threads=2, cpu_data_parallel=True), "cpu", env, host=HOST)
    assert execution.partitions == ((0, 1), (2, 3))
    metadata = {"cpu_execution": execution.contract()}
    validate_resume(metadata, replace(execution, local_rank=1))
    with pytest.raises(ValueError, match="differs"):
        validate_resume(metadata, replace(execution, threads=1))
    with pytest.raises(ValueError, match="CPU budget"):
        select(options(cpu_threads=3, cpu_data_parallel=True), "cpu", env, host=HOST)
    with pytest.raises(ValueError, match="requires|require"):
        select(options(), "cuda", {}, host=HOST)
    assert select(options(cpu_profile=None), "cuda", {}, host=HOST) is None


def test_auto_keeps_reference_thread_count_until_explicit_tuning():
    assert select(options(cpu_profile="auto"), "cpu", {}, host=HOST).threads == 1
    assert select(options(cpu_profile="optimized"), "cpu", {}, host=HOST).threads == 3


def test_cpu_bf16_needs_visible_native_isa(monkeypatch):
    from nanochat.cpu_profiles import runtime

    monkeypatch.setattr(runtime, "detect", lambda: HOST)
    admit_native_bf16.cache_clear()
    try:
        assert resolve_precision_policy("cpu", "auto", cpu_bf16=True).dtype == torch.float32
        with pytest.raises(RuntimeError, match="native BF16 ISA"):
            resolve_precision_policy("cpu", "bfloat16", cpu_bf16=True)
    finally:
        admit_native_bf16.cache_clear()


def test_cpu_inductor_rejects_disabled_dynamo():
    with pytest.raises(ValueError, match="TORCHDYNAMO_DISABLE"):
        select(options(cpu_compile="inductor"), "cpu", {"TORCHDYNAMO_DISABLE": "1"}, host=HOST)


def test_bf16_cpu_head_retains_fp32_weight_gradient():
    from nanochat.attention.dense import Linear

    generator = torch.Generator().manual_seed(42)
    head = Linear(128, 256, bias=False)
    head.fp32_cpu_backward = True
    x = torch.randn(2, 32, 128, generator=generator).bfloat16().requires_grad_()
    dy = torch.randn(2, 32, 256, generator=generator).bfloat16()
    assert head(x).dtype == torch.bfloat16
    dx, dw = torch.autograd.grad(head(x), (x, head.weight), dy)
    expected_dx = dy.double() @ head.weight.detach().bfloat16().double()
    expected_dw = dy.flatten(0, 1).double().T @ x.detach().flatten(0, 1).double()
    assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32
    # Input gradients return in activation dtype, so compare to the unrounded reference.
    assert float((dx.double() - expected_dx).norm() / expected_dx.norm()) <= 0.004
    assert float((dw.double() - expected_dw).norm() / expected_dw.norm()) <= 1e-6


@pytest.mark.parametrize("kv_heads", [4, 2, 1])
@pytest.mark.parametrize("layout", ["causal", "window", "packed"])
def test_cpu_sdpa_forward_backward_fp64_reference(kv_heads, layout):
    for route in ("reference", "grouped"):
        result = attention_probe(4, kv_heads, 32, 32, route=route, layout=layout)
        assert result["finite"]
        assert max(result["relative_l2"].values()) <= 1e-6
        assert any("attention" in key for key in result["kernels"])


def test_cpu_grouped_packed_document_has_no_cross_document_gradient():
    generator = torch.Generator().manual_seed(92)
    q, k, v = (torch.randn(1, 12, heads, 16, generator=generator).requires_grad_() for heads in (4, 1, 1))
    docs = torch.tensor([[0] * 5 + [1] * 7])
    backend = replace(SDPA, cpu_attention="grouped")
    output = flash_attn_func(q, k, v, causal=True, document_ids=docs, backend=backend)
    for gradient in torch.autograd.grad(output[:, 5:].sum(), (q, k, v)):
        assert torch.count_nonzero(gradient[:, :5]) == 0
        assert torch.count_nonzero(gradient[:, 5:]) > 0
