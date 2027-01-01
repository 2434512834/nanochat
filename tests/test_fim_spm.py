"""Infilling order, conditional draws, shifted supervision and replay contracts."""
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat import prefetch
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as loader
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.fim import FillMiddle, MARKERS, check_fim_rates
from scripts import stage_train
from scripts.mid_train import compile_plan
from scripts.training_cli import base_parser
from test_base_signal_resume import _write_shard
from test_checkpoint_manager import make_tokenizer, small_config


def _reference_parts(tok, tokens, room, rng, rate, spm_rate):
    """Reconstruct the original full candidate populations for replay comparison."""
    if len(tokens) < 3 or rng.random() >= rate:
        return None
    raw = [tok.decode_single_token_bytes(t) for t in tokens]
    cuts = [i for i, data in enumerate(raw) if not 128 <= data[0] <= 191]
    if cuts:
        try:
            b"".join(raw[cuts[-1]:]).decode("utf8")
        except UnicodeDecodeError:
            pass
        else:
            cuts.append(len(tokens))
    possible = [i for i in range(len(cuts) - 3) if cuts[i + 3] - cuts[i] <= room]
    if not possible:
        return None
    full = [i for i in possible if cuts[i] + room <= len(tokens)]
    index = rng.choice(full) if full else possible[0]
    stop = max(j for j, cut in enumerate(cuts) if cut <= cuts[index] + room)
    left, right = sorted(rng.sample(cuts[index + 1:stop], 2))
    prefix, suffix = tokens[cuts[index]:left], tokens[right:cuts[stop]]
    p, s, m, end = map(tok.encode, MARKERS)
    spm = spm_rate > 0 and rng.random() < spm_rate
    prompt = [tok.get_bos_token_id()] + p + (s + suffix + m + prefix if spm else prefix + s + suffix + m)
    return prompt, tokens[left:right] + end


@pytest.mark.parametrize("room", [3, 8, 37, 200])
@pytest.mark.parametrize("spm", [0., .5, 1.])
def test_window_optimization_preserves_legacy_draws_and_shifted_labels(room, spm):
    tok = make_tokenizer()
    fim = FillMiddle(tok, room + sum(len(tok.encode(m)) for m in MARKERS), .75, spm)
    actual, oracle = random.Random(307), random.Random(307)
    mixed = tok.encode("甲ab🙂cdef乙丙")
    windows = [[], [1, 2], mixed, mixed[1:], mixed[:-1], mixed[2:-2],
               tok.encode("abc"), tok.encode("xyz" * 40), tok.encode("😀" * 9 + "abc")]
    for tokens in windows * 3:
        example = (([], tokens),)
        doc = [tok.get_bos_token_id(), *tokens]
        original = doc.copy()
        base_rng = random.Random(0)
        base_rng.setstate(actual.getstate())
        before = base_rng.getstate()
        expected = _reference_parts(tok, tokens, room, oracle, .75, spm)
        transformed = fim.transform(example, actual)
        reordered = fim.pretrain(doc, base_rng)
        assert actual.getstate() == oracle.getstate()
        assert base_rng.getstate() == (before if len(tokens) > room else oracle.getstate())
        assert doc == original and doc[1:] == tokens
        if expected is None:
            assert transformed is example
        else:
            prompt, answer = expected
            assert transformed == ((prompt + answer[:-1], [-100] * (len(prompt) - 1) + answer),)
        if expected is None or len(tokens) > room:
            assert reordered is doc
        else:
            assert reordered == prompt + answer and reordered is not doc


def test_token_leading_bytes_are_cached_locally_but_trailing_utf8_is_checked(monkeypatch):
    tok = make_tokenizer()
    tokens = tok.encode("甲ab" * 100)
    calls = []
    decode = tok.decode_single_token_bytes

    def count(token):
        calls.append(token)
        return decode(token)

    monkeypatch.setattr(tok, "decode_single_token_bytes", count)
    fim = FillMiddle(tok, 1000, 1.)
    assert fim.eligible((([], tokens),))
    assert len(calls) == len(set(tokens)) + 1  # independent final character check
    calls.clear()
    fim.transform((([], tokens),), random.Random(7))
    assert calls == tokens[-1:]
    calls.clear()
    assert not fim.eligible((([], tok.encode("ab甲")[:-1]),))
    assert calls == tok.encode("甲")[:-1]
    calls.clear()
    assert FillMiddle(tok, 1000, 1.).eligible((([], tokens),))
    assert len(calls) == len(set(tokens)) + 1


def test_finite_psm_replay_binds_seed_without_changing_plain_sequential_data(tmp_path):
    _write_shard(tmp_path / "train/tiny.parquet", offset=100)
    tok = make_tokenizer()

    def batches(seed, state=None, rate=1.):
        return loader(tok, 1, 64, "train", device="cpu", data_dir=[str(tmp_path)], buffer_size=4,
                      finite=True, fim_rate=rate, shuffle_seed=seed, resume_state_dict=state)

    with closing(batches(11)) as current:
        next(current)
        x, y, state = next(current)
        assert state["config"]["shuffle_seed"] == 11
        with closing(batches(11, state)) as resumed:
            rx, ry, _ = next(resumed)
            assert x.equal(rx) and y.equal(ry)
        legacy = dict(state, config=dict(state["config"], shuffle_seed=None))
        bad_type = dict(state, config=dict(state["config"], shuffle_seed=11.0))
        for seed, checkpoint in ((12, state), (11, legacy), (11, bad_type), (True, None)):
            with closing(batches(seed, checkpoint)) as rejected, pytest.raises(ValueError, match="shuffle_seed"):
                next(rejected)
    with closing(batches(None, rate=0.)) as plain:
        assert next(plain)[2]["config"]["shuffle_seed"] is None


@pytest.mark.parametrize("rate", [0., .5, 1.])
def test_prompt_order_supervision_and_rng(rate):
    tok = make_tokenizer()
    p, s, m, end = map(tok.encode, MARKERS)
    head, body, tail = map(tok.encode, "甲乙丙")
    tokens = head + body + tail
    bos = tok.get_bos_token_id()
    limit = sum(map(len, (p, s, m, end, tokens)))
    fim = FillMiddle(tok, limit, 1., rate)
    example = (([bos] + tokens[:-1], tokens),)
    rng, reference = random.Random(42), random.Random(42)
    for _ in range(16):
        # Exactly one window and one pair of character boundaries.
        reference.random()
        reference.choice([0])
        reference.sample([len(head), len(head + body)], 2)
        spm = rate > 0 and reference.random() < rate
        prompt = [bos] + p + (s + tail + m + head if spm else head + s + tail + m)
        assert fim.completion_prompt(head, tail, spm=spm) == prompt
        base_rng = random.Random()
        base_rng.setstate(rng.getstate())
        assert fim.pretrain([bos] + tokens, base_rng) == prompt + body + end
        (x, y), = fim.transform(example, rng)
        assert len(x) == len(y) == limit
        assert x == prompt + body + end[:-1]
        assert y == [-100] * (len(prompt) - 1) + body + end
        assert base_rng.getstate() == rng.getstate() == reference.getstate()


def test_fim_precheck_obeys_unicode_edges_and_room():
    tok = make_tokenizer()
    limit = sum(len(tok.encode(marker)) for marker in MARKERS) + 3
    fim = FillMiddle(tok, limit, 1., 1.)
    for tokens in (tok.encode("甲"), tok.encode("abc")[:-1], tok.encode("ab甲")[:-1], tok.encode("a甲b")):
        example = (([], tokens),)
        assert not fim.eligible(example)
        assert fim.transform(example, random.Random(4)) is example
    partial = (([], tok.encode("甲abc乙")[1:-1]),)
    assert fim.eligible(partial)
    (_, labels), = fim.transform(partial, random.Random(4))
    assert tok.decode([t for t in labels if t >= 0]) == "b" + MARKERS[-1]
    with pytest.raises(ValueError):
        fim.completion_prompt(tok.encode("ab"), tok.encode("c"), spm=True)


@pytest.mark.parametrize("spm", [-.1, 1.1, float("nan"), float("inf"), True])
def test_reject_invalid_spm(spm):
    with pytest.raises(ValueError, match="fim-spm-rate"):
        check_fim_rates(.5, spm)


def test_base_and_mid_settings(tmp_path):
    opts = base_parser().parse_args(["--fim-rate=0.25", "--fim-spm-rate=0.5"])
    assert (opts.fim_rate, opts.fim_spm_rate) == (.25, .5)
    spec = json.loads(Path("configs/training/mid_training.json").read_bytes())
    code = next(stage for stage in spec["stages"] if stage["objective"] == "fim")
    original = compile_plan(spec, tmp_path / "psm")["stages"]
    assert all("--fim-spm-rate" not in stage["args"] for stage in original)
    code["fim_spm_rate"] = .25
    mixed = compile_plan(spec, tmp_path / "mixed")["stages"]
    args, = [stage["args"] for stage in mixed if "--fim-spm-rate" in stage["args"]]
    assert args[args.index("--fim-spm-rate") + 1] == "0.25"
    assert args[args.index("--fim-source") + 1] == "train"
    code["fim_sources"] = ["train", "math"]
    designated = compile_plan(spec, tmp_path / "designated")["stages"]
    code_args, = [stage["args"] for stage in designated if "--fim-rate" in stage["args"]]
    assert [code_args[i + 1] for i, value in enumerate(code_args[:-1]) if value == "--fim-source"] == ["train", "math"]
    code["fim_sources"] = ["replay", "unknown"]
    with pytest.raises(ValueError, match="fim_sources"):
        compile_plan(spec, tmp_path / "unknown")
    code.pop("fim_sources")
    code["fim_rate"] = 0
    with pytest.raises(ValueError, match="positive --fim-rate"):
        compile_plan(spec, tmp_path / "invalid")


def test_cpt_fim_never_transforms_unlisted_replay_or_math():
    from nanochat.training_routes.fim import transform_for_source
    class Fim:
        calls = 0
        def transform(self, example, rng):
            self.calls += 1
            return "infilling"
    fim = Fim()
    for source in ("replay", "math", "knowledge"):
        assert transform_for_source(fim, source, {"train"}, "original", None) == "original"
    assert fim.calls == 0
    assert transform_for_source(fim, "train", {"train"}, "original", None) == "infilling"
    assert fim.calls == 1


@pytest.mark.parametrize("spm", [0., 1.])
def test_base_buffer_replay_binds_order(tmp_path, spm):
    _write_shard(tmp_path / "train/tiny.parquet", offset=100)
    tok = make_tokenizer()

    def batches(rate, state=None):
        return loader(tok, 1, 64, "train", device="cpu", data_dir=[str(tmp_path)], buffer_size=4,
                      fim_rate=1., fim_spm_rate=rate, resume_state_dict=state)

    with closing(batches(spm)) as current:
        next(current)
        x, y, state = next(current)
        assert ("fim_spm_rate" in state["config"]) == bool(spm)
        assert ((MARKERS[0] + MARKERS[1]) in tok.decode(x[0].tolist())) == bool(spm)
        with closing(batches(spm, state)) as resumed:
            rx, ry, _ = next(resumed)
            assert x.equal(rx) and y.equal(ry)
        with closing(batches(1. - spm, state)) as incompatible, pytest.raises(ValueError, match="fim_spm_rate"):
            next(incompatible)


@pytest.mark.parametrize("route", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("prefetch-cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not prefetch.SUPPORTED, reason="requires CUDA and Linux memfd/eventfd")),
])
def test_shuffled_fim_with_long_document_tails_replays_twice(tmp_path, route):
    train = tmp_path / "train"
    train.mkdir()
    for shard in range(2):
        documents = [f"s{shard}r{row}:函数" if row % 2 == 0 else
                     f"shard {shard}, row {row}: " + ("函数 print(x)\n" * (row + 2)) for row in range(8)]
        pq.write_table(pa.table({"text": documents}), train / f"part{shard}.parquet", row_group_size=2)
    tokenizer = make_tokenizer(merges=False)
    args = (tokenizer, 2, 64)
    options = dict(split="train", data_dir=tmp_path, shuffle_seed=71, shuffle_buffer_size=5,
                   tokenizer_batch_size=4, buffer_size=6, independent_documents=True,
                   context_overlap=4, long_doc_fraction=0.5,
                   track_packed_refs=True, fim_rate=0.5, fim_spm_rate=0.5)

    def take(stream, count, device):
        batches = []
        for _ in range(count):
            x, y, state, documents = next(stream)
            tensors = (x, y, documents)
            assert all(t.device.type == device for t in tensors)
            batches.append((tuple(t.to("cpu", copy=True) for t in tensors), json.loads(json.dumps(state))))
        return batches

    def reference_matches(actual, expected):
        for (tensors, state), (expected_tensors, expected_state) in zip(actual, expected, strict=True):
            for tensor, ref_tensor in zip(tensors, expected_tensors, strict=True):
                torch.testing.assert_close(tensor, ref_tensor, rtol=0, atol=0)
            assert state == expected_state

    device = "cpu" if route == "cpu" else "cuda"

    def resume(state):
        resume_options = dict(options, device=device, resume_state_dict=state)
        if route == "prefetch-cuda":
            return prefetch.prefetch(*args, batches=100, capacity=1 << 20, **resume_options)
        return loader(*args, **resume_options)

    with closing(loader(*args, device="cpu", **options)) as continuous:
        reference = take(continuous, 48, "cpu")
    assert max(state["epoch"] for _, state in reference) > 1

    def has_fim(batch):
        (inputs, _, _), _ = batch
        return any(MARKERS[2] in tokenizer.decode(row.tolist()) for row in inputs)

    cutoffs = [i for i, (_, state) in enumerate(reference[:41])
               if any(offset > 1 for offset in state["buffer_offsets"])
               and any(has_fim(batch) for batch in reference[i + 3:i + 5])]
    assert cutoffs, "fixture must put FIM and a pending long-document offset on the replay trajectory"
    cutoff = cutoffs[0]
    with closing(resume(reference[cutoff][1])) as restarted:
        replayed = take(restarted, 5, device)
    reference_matches(replayed, reference[cutoff:cutoff + 5])
    with closing(resume(replayed[3][1])) as restarted_again:
        replayed_again = take(restarted_again, 5, device)
    reference_matches(replayed_again, reference[cutoff + 3:cutoff + 8])


@pytest.mark.parametrize("spm", [0., 1.])
def test_cpt_precheck_and_saved_contract(tmp_path, monkeypatch, capsys, spm):
    tok = make_tokenizer()
    cfg = replace(small_config(tok), sequence_len=64, compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    src, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    args = ["cpt", "--device=cpu", "--steps=1", "--source-step=0", "--example-storage=disk",
            f"--source-dir={src}", f"--output-dir={out}", "--fim-rate=1", f"--fim-spm-rate={spm}",
            "--replay-fraction=0"]
    for split, text in (("train", "甲"), ("validation", "held out"), ("replay", "eligible")):
        path = tmp_path / split
        path.write_text(json.dumps({"text": text}), encoding="utf8")
        args.append(f"--{split}={path}")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        stage_train.main("cpt")
    assert "UTF-8 spans" in capsys.readouterr().err
    (tmp_path / "train").write_text(json.dumps({"text": "甲乙丙"}), encoding="utf8")
    stage_train.main("cpt")
    _, _, meta = build_model(out, 1, torch.device("cpu"), "eval")
    stage = meta["stage_training"]
    assert ("fim_spm_rate" in stage["settings"]) == bool(spm)
    assert stage["settings"].get("fim_spm_rate", 0.) == spm
    assert stage["exposure"]["fim_sequences"] == 1
    assert stage["exposure"]["supervised_tokens"] == len(tok.encode("乙")) + len(tok.encode(MARKERS[-1]))
