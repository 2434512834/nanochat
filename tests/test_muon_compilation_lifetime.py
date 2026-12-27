"""Muon stage specialization must stay independent across model shapes."""

import pytest
import torch

from nanochat.optim import _muon_graph


def test_muon_static_stage_handles_more_shapes_than_dynamo_frame_limit(monkeypatch):
    real_compile = torch.compile
    compilations = []

    def count(graph, inputs):
        compilations.append(graph)
        return graph.forward

    def compile_stage(fn, **kwargs):
        return real_compile(fn, backend=count, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_stage)

    def stage(work):
        work.mul_(2)

    compiled = _muon_graph(stage, dynamic=False)
    shapes = [(1, 2, i) for i in range(2, 14)]
    with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
        for _ in range(2):
            for size in shapes:
                example = torch.ones(size)
                compiled(example)
                torch.testing.assert_close(example, torch.full(size, 2.0))
    assert len(compilations) == len(shapes)
