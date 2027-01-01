"""Exercise execution requests, resume binding and safe planner defaults."""

from argparse import Namespace

import pytest
import torch

from nanochat.gpu_profiles.execution_mode import model_execution, resolve_execution_args
from nanochat.gpu_profiles.stage_graph import configure_stage_execution, enable_training_graphs
from nanochat.training_ops.formal_recipe import _set_stage_runtime


@pytest.mark.parametrize("mode, graph, compile_graph", [
    ("eager", "off", False), ("compile", "off", False),
    ("graph", "on", False), ("compile-graph", "on", True),
])
def test_base_explicit_modes(mode, graph, compile_graph):
    args = Namespace(execution_mode=mode)
    resolve_execution_args(args, base=True, argv=[])
    assert (args.cuda_graph, args.compile_graph_model) == (graph, compile_graph)


def test_resume_rejects_graph_switch_and_mode_changes():
    args = Namespace(execution_mode=None, cuda_graph="on")
    resolve_execution_args(args, saved={"cuda_graph": "off"}, argv=[])
    assert args.cuda_graph == "off"
    with pytest.raises(ValueError, match="checkpoint training request"):
        resolve_execution_args(Namespace(execution_mode="compile"), saved={"cuda_graph": "off"}, argv=[])
    saved = {"model_execution": model_execution("compile")}
    with pytest.raises(ValueError, match="Resolved model execution differs"):
        model_execution("eager", saved=saved)


def test_resume_accepts_the_original_legacy_flag_after_strict_sft_replay():
    saved = {"execution_mode": "eager", "cuda_graph": "off"}
    args = Namespace(execution_mode=None, cuda_graph="off")
    resolve_execution_args(args, saved=saved, argv=["--cuda-graph=off"])
    assert (args.execution_mode, args.cuda_graph) == ("eager", "off")
    with pytest.raises(ValueError, match="cannot override"):
        resolve_execution_args(Namespace(execution_mode=None, cuda_graph="on"),
                               saved=saved, argv=["--cuda-graph=on"])


def test_native_graph_and_plan_conflicts():
    with pytest.raises(ValueError, match="BASE explicit Graph"):
        resolve_execution_args(Namespace(execution_mode="graph"), argv=[])
    with pytest.raises(ValueError, match="one CUDA rank"):
        configure_stage_execution(torch.nn.Identity(), Namespace(execution_mode="inductor-graph"), "cpu")
    explicit = {"args": ["--execution-mode=compile"]}
    _set_stage_runtime(explicit, {"cuda-graph": "off", "device": "cpu"})
    assert explicit["args"] == ["--execution-mode=compile", "--device=cpu"]
    with pytest.raises(ValueError, match="cannot mix"):
        _set_stage_runtime({"args": ["--execution-mode=eager", "--cuda-graph=on"]}, {"cuda-graph": "off"})


def test_stage_compile_dispatch_is_idempotent_and_leaves_eval_eager(monkeypatch):
    parameters = []
    calls = []

    def compile_forward(forward, **options):
        parameters.append(options)

        def compiled(*args, **kwargs):
            calls.append("compiled")
            return forward(*args, **kwargs)

        return compiled

    monkeypatch.setattr("nanochat.gpu_profiles.stage_graph.compile_isolated", compile_forward)
    model = torch.nn.Linear(1, 1)
    enable_training_graphs(model, graphs=False)
    enable_training_graphs(model, graphs=False)
    model(torch.ones(1)).sum().backward()
    model.eval()(torch.ones(1))
    assert calls == ["compiled"]
    assert parameters == [{"dynamic": False, "options": {"triton.cudagraphs": False}}]


def test_explicit_inductor_graph_rejects_compiler_skip(monkeypatch):
    from torch._dynamo.utils import counters

    def fake_compile(forward, **options):
        def compiled(value):
            counters["inductor"]["cudagraph_skips"] += 1
            return forward(value)
        return compiled

    monkeypatch.setitem(counters["inductor"], "cudagraph_skips", 0)
    monkeypatch.setattr("nanochat.gpu_profiles.stage_graph.compile_isolated", fake_compile)
    model = torch.nn.Linear(1, 1)
    enable_training_graphs(model, required=True)
    with pytest.raises(RuntimeError, match="could not capture"):
        model(torch.ones(1))
