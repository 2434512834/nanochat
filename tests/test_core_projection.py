"""Dense references and opt-in routing for CORE continuation projection."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from eval import core_eval
from nanochat.gpt import GPT, GPTConfig
from eval import base_eval


class _Bytes:
    def get_bos_token_id(self):
        return 0

    def __call__(self, prompts, *, prepend):
        return [[prepend, *prompt.encode()] for prompt in prompts]


class _NextByte:
    config = SimpleNamespace(vocab_size=128)

    def __call__(self, ids, *, logits_mode="all"):
        self.ids = ids
        states = ids.unsqueeze(-1) + 1
        return states if logits_mode == "hidden" else self._project_logits(states)

    def _project_logits(self, states):
        self.projected = states
        return states.eq(torch.arange(self.config.vocab_size)).bfloat16()


def _meta(task):
    return dict(task_type=task, num_fewshot=0, continuation_delimiter="")


@pytest.mark.parametrize("task,item,rows,correct", [
    ("multiple_choice", dict(query="a", choices=["b", "def"], gold=0), 4, True),
    ("schema", dict(context_options=["xzz", "a"], continuation="bc", gold=1), 4, True),
    ("language_modeling", dict(context="a", continuation="bc"), 2, True),
    ("language_modeling", dict(context="a", continuation="bd"), 2, False),
])
def test_only_predecessors_are_projected_with_full_context(task, item, rows, correct):
    model = _NextByte()
    args = (0, model, _Bytes(), [item], "cpu", _meta(task))
    assert core_eval.evaluate_example(*args) is correct
    full_ids = model.ids
    assert model.projected.shape[:2] == full_ids.shape
    assert core_eval.evaluate_example(*args, project_scored=True) is correct
    assert torch.equal(model.ids, full_ids)
    assert model.projected.shape == (rows, 1)


@torch.no_grad()
def test_native_projection_matches_dense_losses_and_predictions():
    config = GPTConfig(sequence_len=8, vocab_size=67, n_layer=1, n_head=1, n_kv_head=1,
                       n_embd=32, window_pattern="L", compute_dtype="float32")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        model = GPT(config).eval()
        model.init_weights()
        model.configure_attention_backend(torch.device("cpu"), "sdpa")
    ids = torch.tensor([[0, 66, 3, 5, 0, 0, 0, 0], [0, 12, 34, 56, 1, 2, 3, 4]])
    dense = model(ids)
    losses, predictions = core_eval._project_scored_spans(model, ids, [1, 6], [4, 8], True)
    expected = torch.cat([dense[0, :3], dense[1, 5:7]])
    labels = torch.tensor([66, 3, 5, 3, 4])
    assert [len(part) for part in losses] == [3, 2]
    torch.testing.assert_close(torch.cat(losses), torch.nn.functional.cross_entropy(
        expected, labels, reduction="none",
    ))
    assert torch.equal(predictions, expected.argmax(-1))


def test_scored_projection_is_explicit_and_rejects_nonfinite_scores():
    data = [dict(context="a", continuation="b")]
    args = (_Bytes(), data, "cpu", _meta("language_modeling"))

    def external(ids):
        return _NextByte()(ids)

    assert core_eval.evaluate_task(external, *args) == 1.0
    with pytest.raises(ValueError, match="requires logits_mode"):
        core_eval.evaluate_task(external, *args, project_scored=True)

    class Broken(_NextByte):
        def _project_logits(self, states):
            return super()._project_logits(states).fill_(float("nan"))

    with pytest.raises(ValueError, match="NaN or Inf at a scored position"):
        core_eval.evaluate_task(Broken(), *args, project_scored=True)


@pytest.mark.parametrize("bad_id", [-100, 128])
def test_invalid_target_fails_before_forward(bad_id):
    class Broken(_Bytes):
        def __call__(self, prompts, *, prepend):
            return [[prepend, 1], [prepend, 1, bad_id]]

    model = _NextByte()
    data = [dict(context="a", continuation="b")]
    with pytest.raises(ValueError, match="invalid token ID"):
        core_eval.evaluate_task(model, Broken(), data, "cpu", _meta("language_modeling"), project_scored=True)
    assert not hasattr(model, "ids")


def test_mixed_projection_modes_fail_before_score_reduction(monkeypatch):
    def gather(statuses, local):
        statuses[:] = [local, ((1, 1), None)]

    monkeypatch.setattr(core_eval.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(core_eval.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(core_eval.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(core_eval.dist, "all_gather_object", gather)
    monkeypatch.setattr(core_eval.dist, "all_reduce", lambda *a, **kw: pytest.fail("unexpected reduction"))
    data = [dict(context="a", continuation="b")]
    with pytest.raises(ValueError, match="projection mode"):
        core_eval.evaluate_task(_NextByte(), _Bytes(), data, "cpu", _meta("language_modeling"),
                                project_scored=True)


def test_core_cli_projection_is_opt_in_and_keeps_dense_report(tmp_path, monkeypatch):
    task = dict(label="demo", dataset_uri="demo.jsonl", icl_task_type="language_modeling",
                continuation_delimiter="")
    (tmp_path / "core.yaml").write_text(json.dumps({"icl_tasks": [task]}), encoding="utf-8")
    (tmp_path / "eval_data").mkdir()
    (tmp_path / "eval_data/demo.jsonl").write_text(
        json.dumps(dict(context="a", continuation="b")), encoding="utf-8")
    (tmp_path / "eval_meta_data.csv").write_text("Eval Task,Random baseline\ndemo,0\n", encoding="utf-8")
    model = _NextByte()
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: str(tmp_path))
    monkeypatch.setattr(base_eval, "get_base_dir", lambda: str(tmp_path))
    monkeypatch.setattr(base_eval, "compute_init", lambda dev: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(base_eval, "compute_cleanup", lambda: None)
    monkeypatch.setattr(base_eval, "load_model", lambda *a, **kw: (
        model, _Bytes(), {"step": 2, "model_config": {"sequence_len": 8}},
    ))
    argv = ["base_eval", "--eval=core", "--device-type=cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    base_eval.main()
    assert model.projected.shape == (1, 3, 1)
    output = tmp_path / "base_eval/base_model_000002.csv"
    dense = output.read_bytes()
    monkeypatch.setattr(sys, "argv", [*argv, "--core-project-scored"])
    base_eval.main()
    assert model.projected.shape == (1, 1)
    assert (output.parent / "base_model_000002_core_project_scored.csv").read_bytes() == dense
    assert output.read_bytes() == dense


def test_core_projection_flag_requires_core(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["base_eval", "--eval=sample", "--core-project-scored"])
    with pytest.raises(SystemExit):
        base_eval.main()
    assert "--core-project-scored requires CORE" in capsys.readouterr().err
