import json
from types import SimpleNamespace

import pytest
import torch

from scripts import lccc_architecture_sweep as sweep
from eval.context_probes import KINDS, POSITIONS, PROBE_VERSION, SCORING_RULES_VERSION, summarize_probes
from nanochat.context_policy import resolve_context_policy
from eval.context_validation import apply_validation_report, validation_record
from nanochat.checkpoint_manager import tokenizer_sha256
from test_checkpoint_manager import make_tokenizer


def test_candidate_cli_real_checkpoint_does_not_promote_untrained_model(tmp_path, monkeypatch):
    from dataclasses import asdict
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.checkpoint_manager import save_checkpoint
    from eval.context_eval import main

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tok = make_tokenizer()
    cfg = GPTConfig(sequence_len=256, long_window=1024, n_embd=32, n_layer=1, n_head=2,
                    n_kv_head=1, vocab_size=tok.get_vocab_size(), compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.zero_()
    save_checkpoint(tmp_path / "base_checkpoints/demo", 1, model.state_dict(), None,
                    {"model_config": asdict(cfg)}, tokenizer=tok)
    path = tmp_path / "report.json"
    main(["--model-tag", "demo", "--step", "1", "--source", "base", "--candidate-max-len", "768",
          "--target-lengths", "764", "--max-new-tokens", "4", "--device-type", "cpu",
          "--attention-backend", "sdpa", "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["protocol"]["candidate_max_len"] == 768
    assert report["summary"]["by_target_length"]["764"]["scored"] == 24
    assert report["validation_record"] is None


def test_sweep_replays_exact_winner_and_seed_grid(tmp_path, monkeypatch):
    make_tokenizer().save(tmp_path / "tokenizer")
    calls = []
    def run(root, dataset, reference, arm, seed, base, sft, **options):
        root.mkdir()
        calls.append((arm, seed, base, sft, options["test"]))
        return dict(status="complete", sft={"final": {"bpb": 1 / arm.head_dim + 1 / arm.ffn_hidden_dim,
                                                       "qualification": {"accepted": True}}})
    monkeypatch.setattr(sweep, "train_arm", run)
    output = tmp_path / "search"
    args = [str(tmp_path), str(tmp_path), str(output), "--layout", "96", "6", "6",
            "--layout", "96", "6", "12", "--ffn-hidden-dim", "256", "--ffn-hidden-dim", "384",
            "--seed", "7", "--seed", "12", "--confirm", "600", "300"]
    sweep.main(args)
    report = json.loads((output / "report.json").read_text())
    assert len(report["arms"]) == 8 and len(calls) == 17
    winner, seed, base, sft, confirm = calls[-1]
    assert (winner.tag, winner.head_dim, winner.ffn_hidden_dim) == (report["winner"], 12, 384)
    assert (seed, base, sft, confirm) == (7, 600, 300, True)
    assert all(len(row["runs"]) == 2 and row["std_bpb"] == 0 for row in report["arms"].values())
    with pytest.raises(SystemExit):
        sweep.main(args + ["--layout", "96", "6", "6"])


def test_meta_plan_bounds_cost_and_filters_params(tmp_path):
    make_tokenizer().save(tmp_path / "tokenizer")
    output = tmp_path / "plan"
    sweep.main([str(tmp_path), str(tmp_path), str(output), "--plan-only", "--flops", "1e13", "2e13",
                "--activation", "relu2", "--activation", "swiglu", "--target-params", "1"])
    arms = json.loads((output / "report.json").read_text())["arms"]
    assert len(arms) == 12
    for arm in arms.values():
        assert arm["status"] == "outside_parameter_budget"
        for estimated, ceiling in zip(arm["estimated_flops"], (1e13, 2e13)):
            assert estimated <= ceiling < estimated + arm["flops_per_token"] * 4096


def test_candidate_report_bound_to_runtime_and_complete_evidence():
    tok = make_tokenizer()
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=256), attention_backend="sdpa",
                            window_sizes=[(1024, 0)], cos=torch.zeros(1, 2048), sin=torch.zeros(1, 2048))
    meta = dict(checkpoint_id="abc", tokenizer_verified=True)
    model.context_policy = resolve_context_policy(model.config, meta)
    protocol = dict(version=PROBE_VERSION, scoring_rules_version=SCORING_RULES_VERSION,
                    train_context_len=256, checkpoint_id="abc", tokenizer_sha256=tokenizer_sha256(tok),
                    compute_dtype="torch.float32", attention_backend="sdpa", repeats=2,
                    candidate_max_len=1024, max_new_tokens=24, target_input_lengths=[1000])
    rows = [dict(id=f"{p}-{k}-{i}", position=p, kind=k, target_input_tokens=1000, actual_input_tokens=990+i,
                 status="scored", normalized_correct=True, strict_correct=True, truncated=False,
                 finish_reason="eos", context_limit=1024, max_new_tokens=24)
            for p in POSITIONS for k in KINDS for i in range(2)]
    report = dict(protocol=protocol, items=rows, summary=summarize_probes(rows))
    report["validation_record"] = validation_record(model, tok, meta, report)
    policy = apply_validation_report(model, tok, meta, report)
    assert policy.runtime_max_len == 990 and model.context_policy.runtime_max_len == 256
    policy.check_request(970, 20, model=model)
    with pytest.raises(ValueError):
        policy.check_request(970, 21, model=model)
    with pytest.raises(ValueError):
        apply_validation_report(model, tok, dict(meta, checkpoint_id="other"), report)
    with pytest.raises(ValueError):
        apply_validation_report(model, make_tokenizer("rank"), meta, report)
    for key, bad in (("finish_reason", "length"), ("actual_input_tokens", 989)):
        with pytest.raises(ValueError):
            apply_validation_report(model, tok, meta, dict(report, items=[dict(rows[0], **{key: bad}), *rows[1:]]))
    for row in rows:
        if row["position"] == "middle":
            row["normalized_correct"] = False
    assert validation_record(model, tok, meta, report) is None
