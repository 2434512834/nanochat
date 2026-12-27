import copy
import json
from dataclasses import replace

import pytest
import torch

from nanochat.experiment_comparison import compare_paired_runs
from tests.test_experiment_comparison import run


@pytest.mark.parametrize("case", ["null_identity", "extra_control", "absent_config"])
def test_comparison_rejects_incomplete_or_unmatched_evidence(case):
    baseline, candidate = run("baseline", 1, 0.4), run("candidate", 1, 0.5)
    if case == "null_identity":
        baseline["controls"]["data_sha256"] = None
        candidate["controls"].pop("data_sha256")
    elif case == "extra_control":
        candidate["controls"]["initial_weights_sha256"] = "different"
    else:
        baseline["effective_config"]["some_feature"] = None
    with pytest.raises(ValueError):
        compare_paired_runs([baseline, candidate], changed_factor="attention_backend", metric="accuracy")


def test_strict_comparison_validates_digest_and_budget():
    rows = []
    for seed in (1, 2, 3):
        for condition in ("baseline", "candidate"):
            row = run(condition, seed, 0.4 if condition == "baseline" else 0.5)
            row["schema_version"] = 2
            for key in row["controls"]:
                if key.endswith("_sha256"):
                    row["controls"][key] = "a" * 64
            rows.append(row)
    kwargs = dict(changed_factor="attention_backend", metric="accuracy")
    assert compare_paired_runs(rows, **kwargs)["pairs"] == 3
    for key, value in (("budget_tokens", True), ("budget_tokens", 1 << 63), ("data_sha256", "not-a-hash")):
        invalid = copy.deepcopy(rows)
        invalid[1]["controls"][key] = value
        with pytest.raises(ValueError):
            compare_paired_runs(invalid, **kwargs)


@pytest.mark.parametrize("mutation, expected", [(None, ["bigram"]), ("worse", []), ("missing", []),
                                                ("duplicate", []), ("speed", []), ("nan", []),
                                                ("no_dense", []), ("memory", [])])
def test_architecture_promotion_requires_every_confirmation_seed(mutation, expected):
    from experiments.architecture_promotion import CONFIRMATION_SEEDS, PILOT_SEEDS, verify_promotion

    dense = dict(bpb=1.0, tokens_per_sec=100, peak_mib=10)
    edge = dict(bpb=0.99, tokens_per_sec=25, peak_mib=20)
    pilot = {seed: dict(dense=dense, bigram=dict(edge, bpb=0.9)) for seed in PILOT_SEEDS}
    confirmation = {seed: dict(dense=dense.copy(), bigram=edge.copy()) for seed in CONFIRMATION_SEEDS}
    row = confirmation[101]
    if mutation == "worse":
        row["bigram"]["bpb"] = 1.2
    elif mutation == "missing":
        del confirmation[101]
    elif mutation == "duplicate":
        confirmation["101"] = row
    elif mutation == "speed":
        row["bigram"]["tokens_per_sec"] = 0
    elif mutation == "nan":
        row["bigram"]["bpb"] = float("nan")
    elif mutation == "no_dense":
        del row["dense"]
    elif mutation == "memory":
        row["bigram"]["peak_mib"] = 20.0001
    result = verify_promotion(dict(pilot=pilot, confirmation=confirmation, promoted=["bigram"]))
    assert result["pilot_shortlist"] == ["bigram"]
    assert result["promoted"] == expected


def test_lccc_uses_bound_full_precision_validation(tmp_path):
    from scripts.lccc_architecture_sweep import metrics, rank_arms

    def arm(name, bpb, accepted):
        root = tmp_path / name
        path = root / "chatsft_checkpoints" / name
        path.mkdir(parents=True)
        identity = {"step": 12, "checkpoint_id": name}
        (path / "labels.json").write_text(json.dumps({"final": identity}))
        (path / "meta_000012.json").write_text(json.dumps({**identity, "model_config": {}}))
        (root / "chat_sft.log").write_text("Step 12 | Validation bpb: 1.8000 allocated: 10 MiB | reserved: 20 MiB")
        record = {**identity, "chatcore": {}, "test": None,
                  "validation": {"bpb": bpb, "valid_targets": 2, "valid_bytes": 8,
                                 "qualification": {"accepted": accepted}}}
        report = path / "sft_eval_000012.json"
        report.write_text(json.dumps(record))
        return root, report, record

    roots = {name: arm(name, bpb, qualified) for name, bpb, qualified in
             (("higher", 1.800041, True), ("lower", 1.800012, True), ("unqualified", 1.80, False))}
    arms = {}
    for name in ("higher", "lower"):
        measured = metrics(roots[name][0], "chat_sft", "chatsft_checkpoints", name)
        arms[name] = {"runs": {"41": dict(status="complete", sft=measured)}}
    assert rank_arms(arms, [41]) == ["lower", "higher"]
    assert rank_arms(arms, [41, 83]) == []
    with pytest.raises(ValueError, match="unqualified"):
        metrics(roots["unqualified"][0], "chat_sft", "chatsft_checkpoints", "unqualified")
    root, report, record = roots["lower"]
    report.write_text(json.dumps({**record, "checkpoint_id": "wrong"}))
    with pytest.raises(ValueError, match="different checkpoint"):
        metrics(root, "chat_sft", "chatsft_checkpoints", "lower")


def small_model(**overrides):
    from nanochat.gpt import GPT, GPTConfig

    defaults = dict(n_layer=1, n_embd=32, n_head=4, n_kv_head=2, sequence_len=32,
                    vocab_size=64, compute_dtype="float32")
    model = GPT(GPTConfig(**(defaults | overrides)))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model


def test_zero_weight_shared_mtp_matches_moe_step_and_rng():
    from nanochat.training_routes.experts import finish_routing

    torch.manual_seed(0)
    baseline = small_model(experts=4, expert_top_k=1, router_bias_rate=0.1)
    for expert in baseline.transformer.h[0].mlp.experts:
        torch.nn.init.normal_(expert.c_proj.weight, std=0.1)
    candidate = copy.deepcopy(baseline)
    ids = torch.randint(64, (1, 8))
    outputs = []
    for model, options in ((baseline, {}), (candidate, {"mtp_depth": 2, "mtp_weight": 0, "mtp_bos": 0})):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before_rng = torch.get_rng_state()
        loss = model(ids, targets=ids, loss_reduction="sum", **options)
        loss.backward()
        counts = model.transformer.h[0].mlp.pending_counts.clone()
        grads = {name: p.grad.clone() if p.grad is not None else None for name, p in model.named_parameters()}
        optimizer.step()
        finish_routing(model)
        assert torch.equal(before_rng, torch.get_rng_state())
        outputs.append((loss.detach(), counts, grads, optimizer.state_dict()))
    assert outputs[0][1].sum().item() == outputs[1][1].sum().item() == 8
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    torch.testing.assert_close(baseline.state_dict(), candidate.state_dict(), atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(baseline.eval()(ids), candidate.eval()(ids), atol=0, rtol=0)


def test_zero_weight_dedicated_decoder_rejected_before_forward():
    model = small_model(mtp_attention=True)
    ids = torch.arange(8)[None]
    with pytest.raises(ValueError, match="dedicated MTP decoder requires positive"):
        model(ids, targets=ids, loss_reduction="sum", mtp_depth=2, mtp_weight=0, mtp_bos=0)


@torch.no_grad()
def test_advanced_a3_cache_invalidated_at_replacement_parameter_leaf():
    from test_advanced_architecture import build, small

    model = build(small(3), torch.device("cpu")).eval()
    ids = torch.arange(6)[None]
    first = model.new_cache()
    model(ids[:, :5], kv_cache=first)
    leaf = model.transformer.h[0].attn.qkv
    leaf.load_state_dict({"weight": leaf.weight + 0.01})
    with pytest.raises(ValueError, match="another model"):
        model(ids[:, 5:], kv_cache=first)
    second = model.new_cache()
    model(ids[:, :5], kv_cache=second)
    with pytest.raises(RuntimeError, match="size mismatch"):
        leaf.load_state_dict({"weight": leaf.weight[:1]})
    with pytest.raises(ValueError, match="another model"):
        model(ids[:, 5:], kv_cache=second)
    torch.testing.assert_close(model(ids, kv_cache=model.new_cache()), model(ids), atol=1e-6, rtol=1e-4)


def test_zero_weight_moe_and_mrope_base_four_updates_replay(tmp_path, monkeypatch):
    import test_base_four_step_resume as replay

    prepare = replay._prepare

    def configure(root, patches, hook):
        full, part, args = prepare(root, patches, hook)
        replacements = {"depth": 4, "aspect-ratio": 8, "head-dim": 8, "attention": "gdn+qsa"}
        for name, value in replacements.items():
            prefix = "--" + name + "="
            i = next(i for i, arg in enumerate(args) if arg.startswith(prefix))
            args[i] = prefix + str(value)
        args.remove("--attention-dropout=.2")
        args.extend(("--qsa-rope-type=mrope", "--qsa-budget=4", "--experts=4", "--expert-top-k=1",
                     "--router-bias-rate=0.1", "--mtp-depth=2", "--mtp-weight=0"))
        return full, part, args

    monkeypatch.setattr(replay, "_prepare", configure)
    replay._assert_base_four_updates(tmp_path, monkeypatch)


@pytest.mark.parametrize("dimension", [2, 4, 6, 8])
def test_mrope_requires_three_actual_query_and_index_pairs(dimension):
    args = dict(n_layer=4, qsa_budget=4, qsa_rope_type="mrope",
                qsa_rope_dim=dimension, qsa_index_dim=dimension)
    if dimension < 6:
        with pytest.raises(ValueError, match="three rotary"):
            small_model(**args)
        return
    model = small_model(**args)
    ids = torch.arange(24)[None]
    axis = torch.arange(ids.numel()).view(1, -1, 1).expand(-1, -1, 3)
    with torch.no_grad():
        assert torch.isfinite(model(ids, mrope_position_ids=axis)).all()


@torch.no_grad()
def test_qsa_stable_ties_preserve_legal_prefixes():
    from nanochat.engine import KVCache

    torch.manual_seed(1)
    model = small_model(n_layer=4, n_head=1, n_kv_head=1, qsa_budget=4, text_profile="qwen4").eval()
    ids = torch.arange(32)[None]
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.04)
        if hasattr(block.attn, "index_q"):
            block.attn.index_q.weight.zero_()

    def cache():
        return KVCache(1, 1, 32, model.config.attention_head_dim, 4, "cpu",
                       model.compute_dtype, **model.kv_cache_options())

    expected = model(ids)[:, :12]
    torch.testing.assert_close(model(ids[:, :12]), expected, atol=1e-5, rtol=1e-4)
    for chunks in ([1] * 12, [5, 7]):
        state = cache()
        actual = torch.cat([model(chunk, kv_cache=state) for chunk in ids[:, :12].split(chunks, 1)], 1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    docs = (torch.arange(32)[None] >= 12).to(torch.long)
    torch.testing.assert_close(model(ids, document_ids=docs)[:, :12], expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("route", [{}, {"attention_variant": "gdn"}, {"qsa_budget": 4},
                                  {"dsa_top_k": 4, "dsa_mla": True}])
def test_total_storage_budget_accounts_for_hybrid_state(route):
    from nanochat.continuous_batch import ContinuousBatch
    from tests.test_continuous_batch import _engine

    engine = _engine(route)
    args = dict(prefill_chunk_size=5)
    prompt = [10, 11, 12, 13, 14, 15]
    probe = ContinuousBatch(engine, 1, **args)
    key = probe.submit(prompt, 1)
    assert not probe.tick()
    cache = probe.active[key].cache
    size = probe._storages([cache])
    assert size == probe._storages([cache, cache])
    assert probe.cancel(key)
    for limit in (size, size - 1):
        queue = ContinuousBatch(engine, 1, total_cache_budget=limit, **args)
        request = queue.submit(prompt, 1)
        assert not queue.tick()
        if limit == size:
            assert queue.active[request].cache.get_pos() == 5
            assert queue.cancel(request)
        else:
            assert request not in queue.active
            assert "budget exhausted" in queue.take_errors()[request]


@pytest.mark.parametrize("gap", [0., None])
def test_real_indexer_cli_skips_single_key_supervision(tmp_path, monkeypatch, gap):
    import sys
    from nanochat.checkpoint_manager import save_checkpoint, build_model
    from nanochat.model_config import bind_model_config
    from scripts import indexer_train
    from tests.test_checkpoint_manager import make_tokenizer, small_config
    from nanochat.gpt import GPT

    torch.manual_seed(42)
    tokenizer = make_tokenizer()
    config = replace(small_config(tokenizer), dsa_top_k=4, dsa_score_gap=gap,
                     n_head=4, n_kv_head=4, compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    source, output = tmp_path / "original", tmp_path / "trained"
    save_checkpoint(source, 1, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    data = tmp_path / "tiny.jsonl"
    data.write_text('{"text":"abcdefgh"}\n{"text":"mnopqrst"}\n')
    monkeypatch.setattr(sys, "argv", ["indexer", "--source-dir", str(source), "--source-step", "1",
                                      "--data", str(data), "--output-dir", str(output), "--selected-only"])
    if gap == 0.:
        with pytest.raises(ValueError, match="0 effective updates"):
            indexer_train.run()
        assert not list(output.glob("meta_*.json"))
    else:
        indexer_train.run()
        _, _, metadata = build_model(output, 2, torch.device("cpu"), "eval")
        assert metadata["indexer_effective_updates"] == 2
def test_bf16_longformer_document_perturbation_same_shape():
    torch.manual_seed(21)
    model = small_model(n_layer=4, n_kv_head=4, attention_variant="longformer", compute_dtype="bfloat16").eval()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
    ids = torch.randint(64, (2, 29))
    changed = ids.clone()
    changed[:, :5] = (ids[:, :5] + 7) % 64
    docs = (torch.arange(29) >= 5).long().expand_as(ids)
    with torch.no_grad():
        original = model(ids, document_ids=docs)
        replay = model(changed, document_ids=docs)
    assert not torch.equal(original[:, :5], replay[:, :5])
    torch.testing.assert_close(original[:, 5:], replay[:, 5:], atol=1e-6, rtol=1e-4)


def test_moe_preflight_rejects_64_experts_without_gpu_allocation():
    from types import SimpleNamespace
    from nanochat.gpu_profiles.moe import capability_reasons

    with torch.device("meta"):
        model = small_model(experts=64, expert_top_k=4, shared_expert=True)
    reasons = capability_reasons(model, SimpleNamespace(device_batch_size=1), None, torch.device("cuda"), False)
    assert "2–16 experts" in reasons["grouped_gemm"]
    assert "shared expert" in reasons["moe_fusion"]
    assert reasons["tune_gemm"]


def test_moe_residual_recipe_shape_preflight_all_profiles():
    from pathlib import Path
    from nanochat.gpu_profiles import detect
    from nanochat.gpu_profiles.moe import capability_reasons
    from scripts.model_scale import preview_model
    from scripts.scaling_law import plan
    from scripts.training_cli import base_parser

    spec = json.loads(Path("runs/moe_residual_ablation.json").read_bytes())
    checked = []
    for name, flags in plan(spec, True):
        args = base_parser().parse_args(flags)
        model = preview_model(args, 13000, "bfloat16")
        for gpu in ("4060", "3090", "a800"):
            reasons = capability_reasons(model, args, detect.lookup(gpu), torch.device("cuda"), False)
            assert "2–16 experts" in reasons["grouped_gemm"]
            assert reasons["moe_fusion"] and reasons["tune_gemm"]
            checked.append((name, gpu))
    assert len(checked) == 18


def test_all_routed_fixed_width_rejects_ineffective_ffn_ablation():
    from scripts.research_modules import check_distinct, describe
    from scripts.training_cli import base_parser

    def layouts(prefix):
        flags = ["--depth=2", "--aspect-ratio=16", "--head-dim=8", "--model-type=moe",
                 "--experts=4", "--expert-hidden-dim=128", f"--first-dense-layers={prefix}"]
        return {str(width): describe(base_parser().parse_args([*flags, f"--ffn-hidden-dim={width}"]), 128)
                for width in (128, 256)}
    invalid = layouts(0)
    assert invalid["128"]["model_config_sha256"] != invalid["256"]["model_config_sha256"]
    with pytest.raises(ValueError, match="identical effective settings"):
        check_distinct(invalid)
    check_distinct(layouts(1))


def test_benchmark_nonfinite_evidence_can_be_saved_and_gradient_check_is_nontrivial(tmp_path):
    from scripts.bench_attention_training_audit import publish_report, safe_result, validate_timings
    from scripts.bench_full_sequence import compare_gradients

    first_bad = validate_timings([1., float("nan"), 1.], [[1, 1, 1]] * 3, 1.)
    assert first_bad == {"field": "loss", "step": 2}
    row = safe_result({"status": "PASS", "loss_last": float("nan"), "tokens_s": 17.})
    path = tmp_path / "report.json"
    publish_report(path, {"rows": [row, {"status": "PASS"}]})
    assert json.loads(path.read_bytes())["rows"][0] == {
        "status": "FAIL", "loss_last": None, "tokens_s": None, "invalid_fields": ["loss_last"],
        "failure": {"field": "loss_last"},
    }
    reference = {"weight": torch.ones(4), "zero": torch.zeros(2), "unused": None}
    assert compare_gradients(reference, reference)["max_relative_grad_error"] == 0
    with pytest.raises(AssertionError):
        compare_gradients(reference, {**reference, "weight": torch.ones(4) * 2})
    with pytest.raises(ValueError, match="same named parameters"):
        compare_gradients(reference, {"weight": torch.ones(4)})
    with pytest.raises(ValueError, match="Independent reference"):
        compare_gradients(None, reference)


def test_report_labels_unknown_compute_and_residual_initialization_can_align():
    from nanochat.experiments.residual import verify_shared_initialization

    dense = small_model()
    candidate = small_model(residual_mode="learned")
    assert verify_shared_initialization(dense, candidate, seed=1)["differing"]
    result = verify_shared_initialization(dense, candidate, seed=1, align=True)
    assert not result["differing"] and result["unmatched"]
    assert dense.compute_estimate_report()["estimated_flops"] == dense.estimate_flops()
    gdn = small_model(attention_variant="gdn", n_kv_head=4)
    assert gdn.compute_estimate_report(8, decode=True)["estimated_flops"] is None
    for budget in (2, 4):
        dsa = small_model(dsa_top_k=budget, n_kv_head=4)
        assert dsa.compute_estimate_report()["layers"][0]["selection_budget"] == budget
