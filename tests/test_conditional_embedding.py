"""Native compression-control regression cases. No remote data or model required."""

from dataclasses import asdict
import json
import os

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.common import resolve_precision_policy
from nanochat.control import CONTROL_POLICY, control_codes, control_level_for, packed_control_levels
from nanochat.engine import Engine, KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from test_checkpoint_manager import make_tokenizer


def _model(*, enabled=True):
    tokenizer = make_tokenizer()
    config = GPTConfig(sequence_len=32, vocab_size=tokenizer.get_vocab_size(), n_layer=2,
                       n_head=2, n_kv_head=1, n_embd=32, compute_dtype="float32",
                       conditional_embedding=enabled)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(config)
        model.init_weights()
        # Exercise actual inter-token attention and Smear, even before training.
        with torch.no_grad():
            model.smear_lambda.fill_(0.2)
            for block in model.transformer.h:
                block.attn.c_proj.weight.normal_(std=0.01)
            if enabled:
                model.control_embedding.normal_(std=0.15)
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    return model.eval(), tokenizer


def _row(prompt):
    return {"messages": [{"role": "system", "content": "精简等级 3"},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": "精简等级 2"},
                         {"role": "user", "content": "精简等级 1"}]}


def test_only_first_user_instruction_controls_packed_input_positions():
    assert control_level_for(_row("请转述 精简等级 2。")) is None
    assert control_level_for(_row("精简等级 30。")) is None
    assert control_level_for(_row("精简等级 1.5")) is None
    rows = [_row("精简等级 0（保留）"), _row("内容"), _row("精简等级 3。只输出改写。")]
    docs = torch.tensor([[0, 0, 1, -1], [2, 2, 2, -1]], dtype=torch.int32)
    exposures = [(7, 2, 1), (7, 1, 1), (7, 0, 1)]
    levels = packed_control_levels(control_codes(rows), exposures, docs)
    assert levels.tolist() == [[3, 3, -1, -1], [0, 0, 0, -1]]
    padding = packed_control_levels(b"", [], torch.full_like(docs, -1))
    assert padding.eq(-1).all()
    with pytest.raises(ValueError, match="isolated"):
        packed_control_levels(b"", [], None)


def test_legacy_digest_and_fresh_attachment_are_neutral():
    model, _ = _model(enabled=False)
    legacy = bind_model_config(model.config)
    assert "conditional_embedding" not in legacy["model_config"]
    assert parse_model_config(legacy, require_digest=True) == model.config
    assert "control_embedding" not in model.state_dict()
    ids = torch.tensor([[6, 7, 1]])
    reference = model(ids)
    with pytest.raises(ValueError, match="checkpoint"):
        model(ids, control_level=0)
    old_size = model.num_scaling_params()["total"]
    rng = torch.random.get_rng_state()
    model.enable_conditional_embedding()
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert model.num_scaling_params()["total"] == old_size + 4 * model.config.n_embd
    assert bind_model_config(model.config)["model_config_sha256"] != legacy["model_config_sha256"]
    for level in (None, 0, 1, 2, 3):
        torch.testing.assert_close(model(ids, control_level=level), reference, rtol=0, atol=0)
    for bad in (-1, True, 1.0, 4, "1"):
        with pytest.raises(ValueError, match="control_level"):
            model(ids, control_level=bad)


def test_packed_documents_isolate_levels_and_gradients():
    model, _ = _model()
    ids = torch.tensor([[1, 3, 4, 1, 3, 4]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 1]])
    levels = torch.tensor([[0, 0, 0, 3, 3, 3]])
    options = dict(document_ids=docs, reset_document_positions=True, control_level=levels)
    logits = model(ids, **options)
    for part, level in ((slice(0, 3), 0), (slice(3, 6), 3)):
        torch.testing.assert_close(logits[:, part], model(ids[:, part], control_level=level))
    assert not torch.equal(logits[:, :3], logits[:, 3:])
    model.train()
    optimizer = model.setup_optimizer(matrix_optimizer="adamw")
    param = model.control_embedding
    assert sum(p is param for group in optimizer.param_groups for p in group["params"]) == 1
    before = param.detach().clone()
    loss = model(ids, torch.tensor([[-1, -1, -1, -1, 7, 8]]), **options)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(param.grad).all()
    assert torch.count_nonzero(param.grad[:, :3]) == 0
    assert param.grad[:, 3].norm() > 0
    optimizer.step()
    assert not torch.equal(param[:, 3], before[:, 3])
    assert optimizer.state[param]
    model.zero_grad(set_to_none=True)
    model(ids, ids, control_level=torch.full_like(ids, -1)).backward()
    assert param.grad is not None and torch.count_nonzero(param.grad) == 0


@torch.no_grad()
def test_checkpoint_chunked_prefill_and_request_cache_boundaries(tmp_path):
    model, tokenizer = _model()
    checkpoint_manager.save_checkpoint(tmp_path, 1, model.state_dict(), None,
                                       {"model_config": asdict(model.config)}, tokenizer=tokenizer)
    loaded, _, _ = checkpoint_manager.build_model(
        tmp_path, 1, torch.device("cpu"), phase="eval", attention_backend="sdpa",
        precision_policy=resolve_precision_policy("cpu", "float32"),
    )
    ids = torch.tensor([[7, 2, 4, 1, 9, 6]])
    full = model(ids, control_level=3)
    torch.testing.assert_close(full, loaded(ids, control_level=3), rtol=0, atol=0)
    cache = KVCache(1, 1, ids.size(1), 16, 2, "cpu", torch.float32)
    loaded(ids[:, :2], kv_cache=cache, logits_mode="none", control_level=3)
    for level in (None, 1):
        with pytest.raises(ValueError, match="control_level"):
            loaded(ids[:, 2:3], kv_cache=cache, control_level=level)
        assert cache.get_pos() == 2
    for start, end in ((2, 5), (5, 6)):
        actual = loaded(ids[:, start:end], kv_cache=cache, control_level=3)
        torch.testing.assert_close(actual, full[:, start:end])
    cache.reset()
    loaded(ids, kv_cache=cache, control_level=0)
    assert cache.control_level == 0


def test_engine_prefix_cache_separates_controls_and_candidate_replication():
    model, tokenizer = _model()
    engine = Engine(model, tokenizer, prefix_cache_bytes=1 << 20)
    prompt = [7, 5, 3, 9, 4]
    for level in (0, 3, None, 3):
        expected = list(model.generate(prompt, 3, temperature=0, control_level=level))
        results, _ = engine.generate_batch(
            prompt, num_samples=2, max_tokens=3, temperature=0, control_level=level,
            enable_tools=False, stop_on_terminal=False, cache_scope="test", prefill_chunk_size=2,
        )
        assert results == [prompt + expected] * 2
    assert engine.prefix_cache.hits == 1
    assert engine.prefix_cache.misses == 3
    with pytest.raises(ValueError, match="standard text"):
        engine.generate_batch(prompt, control_level=0, speculative=True)


def test_frozen_table_is_excluded_from_unconditioned_rl_optimizer():
    model, _ = _model()
    model.train()
    model.control_embedding.requires_grad_(False)
    optimizer = model.setup_optimizer()
    assert all(p is not model.control_embedding for group in optimizer.param_groups for p in group["params"])
    assert "control_embedding" in model.state_dict()


def test_formal_sft_requires_bound_epoch_and_matching_checkpoint(tmp_path, capsys):
    from nanochat import local_recipe
    from scripts import launch_text, sft_cycle

    args = ["a800", "--plan", "--no-teacher", "--conditional-embedding"]
    with pytest.raises(SystemExit):
        launch_text.main(args)
    assert "requires --sft-local-recipe" in capsys.readouterr().err
    for split in ("train", "dev"):
        rows = [{"task": "style", "messages": [
            {"role": "user", "content": f"精简等级 {i}。{split} text {i}"},
            {"role": "assistant", "content": f"{split} reply {i}"}]} for i in range(4)]
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    spec = dict(seed=42, samples=4, field="task", weights={"style": 1},
                sources=[dict(id="control", path=str(tmp_path), kind="jsonl")])
    frozen, _, _ = local_recipe.build(spec, make_tokenizer(), 4097)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    launch_text.main([*args, "--sft-local-recipe", str(path)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["run_dir"].endswith("-conditional")
    stage = next(s for s in plan["stages"] if s["mode"] == "sft")
    assert "--conditional-embedding" in stage["args"]
    assert "--isolate-conversations=1" in stage["args"]
    assert all("--conditional-embedding" not in s.get("args", []) for s in plan["stages"] if s is not stage)
    train, _ = sft_cycle.audit_rows(stage)
    assert sorted(control_codes(train)) == [1, 2, 3, 4]
    coverage = {"committed_examples": 4, "effective_targets": stage["local_recipe"]["supervised_tokens"]}
    with pytest.raises(ValueError, match="conditional embedding differs"):
        sft_cycle.complete(stage, {"sft_resume": {}, "sft_coverage": coverage}, 2)


@pytest.mark.skipif(os.environ.get("NANOCHAT_RUN_SFT_TRAJECTORY") != "1",
                    reason="opt-in CPU process comparison")
def test_sft_conditional_resume_matches_continuous(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_sft_trajectory import _assert_identical, _prepare_run, _run, _updates

    args, continuous, resumed = _prepare_run(tmp_path, False)
    for split in ("train", "val"):
        rows = [{"text": f"{split} {i}", "turns": [f"精简等级 {i%4}。{split} sample {i}", f"reply {i}"]}
                for i in range(16)]
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / split / "tiny.parquet")
    args.extend(["--isolate-conversations=1", "--reset-conversation-positions=1"])
    result = _run([*args, "--conditional-embedding"], continuous)
    assert result.returncode == 0, result.stdout + result.stderr
    result = _run([*args, "--conditional-embedding"], resumed, crash=True)
    assert result.returncode == 75, result.stdout + result.stderr
    # Resume infers the table from the checkpoint, never reinitializes it.
    result = _run([arg for arg in args if not arg.startswith("--model-step=")] + ["--resume-step=1"], resumed)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _updates(continuous) == _updates(resumed)
    states = [checkpoint_manager.load_checkpoint_with_tokenizer(
        path / "chatsft_checkpoints" / "trajectory", 2, torch.device("cpu"), load_optimizer=True,
    ) for path in (continuous, resumed)]
    for index in (0, 1):
        _assert_identical(states[0][index], states[1][index])
    assert torch.count_nonzero(states[0][0]["control_embedding"]) > 0
    for _, _, meta, _ in states:
        resume = meta["sft_resume"]
        assert resume["config"]["control_policy"]["version"] == CONTROL_POLICY
        counts = meta["sft_exposures"]["control_supervised_tokens"]
        assert not counts["none"] and sum(counts.values()) == resume["committed_targets"]
    assert states[0][2]["sft_resume"]["rank_states"] == states[1][2]["sft_resume"]["rank_states"]
