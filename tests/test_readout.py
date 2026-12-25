"""Readout equivalence and candidate retrieval with independent scoring oracles."""

import hashlib
import itertools
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config

from eval import retrieval
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.readout import pooled_features
from scripts import reward_train


@pytest.fixture
def tiny_model():
    torch.manual_seed(17)
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 128
    model = GPT(cfg)
    model.init_weights()
    return model.eval(), tok


def _samples(kind):
    if kind == "quality":
        return [{"text": t, "label": i % 2} for i, t in enumerate(("x", "短文", "on the road", "中", "12345"))]
    if kind == "pair":
        return [{"prompt": "列举", "chosen": t, "rejected": "不清楚"} for t in ("一", "数学和科学", "是")]
    if kind == "process":
        return [
            {"prompt": "求和", "completions": ["先相加", "等于三", "修正为二", "再核验"], "labels": [1, 0, 1, 1]}
        ]
    return [
        {"prompt": "甲", "response": r, "label": i % 2} for i, r in enumerate(("对", "错了", "重试", "yes", "no"))
    ]


def _reference(model, tok, kind, rows):
    vectors, labels = [], []
    with torch.no_grad():
        for row in rows:
            if kind == "quality":
                x = torch.tensor([tok.encode(row["text"])], device=next(model.parameters()).device)
                vectors.append(model(x, logits_mode="hidden")[0].float().mean(0).cpu())
                labels.append(row["label"])
                continue
            for replies, label in reward_train.examples(row, kind):
                pair = []
                for reply in replies:
                    ids, mask = tok.render_conversation(
                        {
                            "messages": [
                                {"role": "user", "content": row["prompt"]},
                                {"role": "assistant", "content": reply},
                            ]
                        }
                    )
                    pair.append(reward_train.feature(model, ids, mask.index(1)).cpu())
                vectors.append(pair[0] - pair[1] if kind == "pair" else pair[0])
                labels.append(label)
    return torch.stack(vectors), torch.tensor(labels, dtype=torch.float32)


@pytest.mark.parametrize("kind", ["quality", "pair", "outcome", "process"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_readout_matches_independent_spans_and_odd_pair_boundaries(tiny_model, device, kind, monkeypatch):
    model, tok = tiny_model
    model.to(device)
    model.configure_attention_backend(torch.device(device), "sdpa")
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    rows = _samples(kind)
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    expected, labels = _reference(model, tok, kind, rows)
    serial, serial_labels = reward_train.features(model, tok, rows, kind)
    assert torch.equal(serial, expected) and torch.equal(serial_labels, labels)
    calls = []
    hook = model.register_forward_pre_hook(lambda m, args: calls.append(args[0].shape))
    x, y = reward_train.features(model, tok, rows, kind, batch_size=3)
    hook.remove()
    assert len(calls) == 2 and all(b <= 3 for b, _ in calls)
    torch.testing.assert_close(x, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(y, labels) and not x.requires_grad
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(t, initial[k]) for k, t in model.state_dict().items())


def test_nonfinite_unscored_positions_are_excluded(tiny_model):
    model, _ = tiny_model
    rows = [([4, 2, 3], 1, 2, 7), ([1, 5, 6, 7], 1, 4, 9)]

    def hidden(module, args, output):
        return torch.tensor(
            [[[float("nan")], [2.0], [float("inf")], [float("nan")]], [[float("nan")], [5.0], [6.0], [7.0]]]
        )

    model.register_forward_hook(hidden)
    x, labels = pooled_features(model, rows, batch_size=2)
    assert labels == [7, 9] and x.tolist() == [[2.0], [6.0]]
    x, _ = pooled_features(model, rows, batch_size=2, pooling="last")
    assert x.tolist() == [[2.0], [7.0]]
    with pytest.raises(ValueError, match="Nonfinite"):
        pooled_features(model, [([4, 2, 3], 0, 2, 7), rows[1]], batch_size=2)


def test_readout_rejects_empty_invalid_and_overlong(tiny_model):
    model, tok = tiny_model
    for size in (True, -1, 0, 1.5):
        with pytest.raises(ValueError, match="batch size"):
            pooled_features(model, [], batch_size=size)
    for rows in ([], [([4], 0, 0, 1)], [([3], 0, 2, 1)], [([8] * 129, 1, 2, 0)]):
        with pytest.raises(ValueError):
            pooled_features(model, rows)
    with pytest.raises(ValueError, match="evaluation model"):
        pooled_features(model.train(), [], batch_size=2)
    with pytest.raises(ValueError, match="too long"):
        reward_train.features(model.eval(), tok, [{"prompt": "p", "response": "a" * 512, "label": 0}], "outcome")


def test_nonfinite_reward_loss_blocks_optimizer_step(monkeypatch):
    train = (torch.ones(2, 3), torch.tensor([0.0, 1.0]))
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a: pytest.fail("Invalid update"))
    monkeypatch.setattr(reward_train.F, "binary_cross_entropy_with_logits", lambda *a: torch.tensor(float("inf")))
    with pytest.raises(ValueError, match="Nonfinite reward training loss"):
        reward_train.fit(train, train, "quality", 1)


def test_save_interruption_then_simultaneous_retry(tmp_path, monkeypatch):
    path = tmp_path / "head.pt"

    def partial(obj, stream):
        stream.write(b"partial")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", partial)
        with pytest.raises(OSError, match="interrupted"):
            reward_train._save_head(path, {})
    assert not list(tmp_path.iterdir())

    def publish(i):
        try:
            reward_train._save_head(path, {"index": i})
            return i
        except FileExistsError:
            return None

    with ThreadPoolExecutor(4) as workers:
        winners = [i for i in workers.map(publish, range(4)) if i is not None]
    assert winners == [torch.load(path, weights_only=True)["index"]]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_tie_expected_metrics_match_exhaustive_permutations(k):
    for labels in itertools.product((0, 1), repeat=5):
        if sum(labels) in (0, 5):
            continue
        ranks = []
        for left in itertools.permutations(labels[:2]):
            for right in itertools.permutations(labels[2:]):
                order = left + right

                def discount(seq):
                    return sum(v / math.log2(i + 2) for i, v in enumerate(seq[:k]))

                ranks.append(
                    (
                        1 / (1 + order.index(1)),
                        sum(order[:k]) / sum(order),
                        discount(order) / discount(sorted(order, reverse=True)),
                    )
                )
        ref = [sum(col) / len(col) for col in zip(*ranks)]
        assert retrieval._ranking([2, 2, 1, 1, 1], labels, k) == pytest.approx(ref)


CASES = [
    {"query": "首都", "positive": ["北京"], "negative": ["西安", "广州"]},
    {"query": "南方城市", "positive": ["广州"], "negative": ["北京"]},
]


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_retrieval_reuses_documents_and_normalizes_after_truncating(tiny_model, pooling):
    model, tok = tiny_model
    kwargs = {"k": 1, "dimensions": 12, "pooling": pooling, "query_prefix": "问：", "document_prefix": "文："}
    calls = []
    model.register_forward_pre_hook(lambda m, args: calls.append(args[0].size(0)))
    report = retrieval.evaluate(model, tok, CASES, batch_size=3, **kwargs)
    assert calls == [3, 2] and report["encoded_texts"] == 5
    assert report["candidates"] == 5 and report["queries"] == 2

    def vector(text):
        with torch.no_grad():
            h = model(torch.tensor([tok.encode(text)]), logits_mode="hidden")[0]
        return (h[-1] if pooling == "last" else h.mean(0))[:12].double()

    scores = []
    for row in CASES:
        q = vector("问：" + row["query"])
        sims = [
            torch.cosine_similarity(q, vector("文：" + t), dim=0).item() for t in row["positive"] + row["negative"]
        ]
        scores.append(1 + sum(v > sims[0] for v in sims))
    assert report["mrr"] == pytest.approx(sum(1 / r for r in scores) / 2)
    assert report["recall_at_k"] == report["ndcg_at_k"] == scores.count(1) / 2


def test_retrieval_rejects_ambiguous_queries_and_labels(tiny_model):
    model, tok = tiny_model
    for rows in (
        [CASES[0]] * 2,
        [dict(CASES[0], negative=[])],
        [dict(CASES[0], negative=[" 北京 "])],
        [dict(CASES[0], positive=[" "])],
    ):
        with pytest.raises(ValueError):
            retrieval.evaluate(model, tok, rows)
    for options in ({"k": 0}, {"pooling": "cls"}, {"dimensions": 33}, {"dimensions": False}):
        with pytest.raises(ValueError):
            retrieval.evaluate(model, tok, CASES, **options)
    model.register_forward_hook(lambda m, args, out: torch.zeros_like(out))
    with pytest.raises(ValueError, match="Zero retrieval"):
        retrieval.evaluate(model, tok, CASES)


def test_retrieval_cli_binds_checkpoint_and_input(tiny_model, tmp_path, monkeypatch, capsys):
    model, tok = tiny_model
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    data = tmp_path / "retrieval.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in CASES))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrieval",
            "--source-dir",
            str(tmp_path),
            "--source-step",
            "0",
            "--data",
            str(data),
            "--feature-batch-size",
            "2",
            "--pooling",
            "last",
        ],
    )
    retrieval.main()
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["data_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert report["checkpoint_id"] and report["pooling"] == "last"
    data.write_text('{"query":"a","query":"b"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        retrieval.main()
