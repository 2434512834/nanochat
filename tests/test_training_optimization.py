import json
import os
from dataclasses import asdict

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.local_recipe import build, replay
from nanochat.supervised_loss import coefficients_for_window, resolve_region_weights
from tokenizer_test_helpers import make_tokenizer
from scripts.audit_supervision import audit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_packed_fa2_no_cross_document_gradients():
    pytest.importorskip("flash_attn")
    from nanochat.attention.fa2_train import packed_fa2, packed_offsets

    rng = torch.Generator(device="cuda").manual_seed(74)
    inputs = [torch.randn((2, 137, heads, 64), device="cuda", dtype=torch.bfloat16,
                          generator=rng, requires_grad=True) for heads in (4, 2, 2)]
    starts = torch.zeros((2, 137), device="cuda", dtype=torch.bool)
    starts[:, 0] = True
    starts[0, 43] = starts[1, 62] = True
    offsets = packed_offsets(starts)
    assert offsets.tolist() == [0, 43, 137, 199, 274]

    def second_doc(q, k, v):
        return packed_fa2(q, k, v, offsets, (-1, 0), deterministic=True)[0, 43:]

    outside = torch.ones_like(starts)
    outside[0, 43:] = False
    out = second_doc(*inputs)
    with torch.no_grad():
        changed = [x.masked_fill(outside[..., None, None], 0) for x in inputs]
        assert torch.equal(out, second_doc(*changed))
    for grad in torch.autograd.grad(out.float().square().sum(), inputs):
        assert torch.isfinite(grad).all()
        assert grad[~outside].count_nonzero() > 0
        assert grad[outside].count_nonzero() == 0


@pytest.fixture
def tok():
    return make_tokenizer(merges=False)


def pair(user, answer):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def test_worker_alignment(tok):
    item = pair("问题", [{"type": "python", "text": "1+1"}, {"type": "python_output", "text": "2"},
                       {"type": "text", "text": "二"}])
    item["messages"].insert(0, {"role": "system", "content": "测试"})
    item["messages"].extend(pair("x"*75, "y")["messages"])
    data = [item, pair("x", ""), pair("z", "w"), pair("a", "b")]
    weights = resolve_region_weights("token_weighted", overrides=["end=2"])
    rows = list(audit(data, tok, 60, weights, detail=True))
    assert len(rows) == 4 and sum("error" in r for r in rows) == 1
    cut = next(r for r in rows if r.get("cropped_tokens"))
    assert cut["tokens"][-1]["loss_weight"] == 2
    assert {r["role"] for r in cut["tokens"]} >= {"system", "user", "output", "python"}
    assert all(t["target_id"] == -1 for t in cut["tokens"] if t["role"] in ("system", "user", "output"))
    assert not any(t["region"] == "answer" for t in cut["tokens"])
    assert all("tokens" not in r for r in audit(data, tok, 60, weights))


def test_audit_rejections_are_local_and_distinguishable(tok):
    from nanochat.chat_protocol import render_supervised_conversation
    good = pair("问", "答")
    capacity = len(render_supervised_conversation(tok, good)[0])
    data = [["bad"], good["messages"][0], {"messages": good["messages"][:1]},
            pair("问"*30, "答"), pair("问", "答"*30), pair("问", ""), good]
    rows = list(audit(data, tok, capacity, resolve_region_weights("uniform")))
    assert len(rows) == len(data)
    errors = {r["sample_id"]: r["rejection_reason"] for r in rows if "error" in r}
    assert errors == {0: "invalid_record", 1: "invalid_record", 2: "zero_supervision",
                      3: "prompt_too_long", 4: "incomplete_reply", 5: "invalid_record"}
    assert rows[-1]["supervised_tokens"] > 0 and not rows[-1]["cropped_tokens"]
    assert all("tokens" not in r and "messages" not in r for r in rows)


@pytest.mark.parametrize("task,content,verifiable,want", [
    ("GSM8K", [{"type": "text", "text": "Add the values.\n#### 25,000"}], False, "25,000"),
    ("Local", "甲😀", True, "甲😀"),
    ("Local", "普通回答", False, ""),
])
def test_audit_uses_training_answer_masks_and_weights(tok, task, content, verifiable, want):
    from nanochat.reasoning.protocol import REGION_IDS
    from scripts.chat_sft_core import render_sft_example

    conversation = pair("问题", content)
    end = tok.encode_special("<|assistant_end|>")
    ids, mask, regions, _ = render_sft_example(tok, conversation, 160, end, task=task, verifiable=verifiable)
    weights = resolve_region_weights("token_weighted", overrides=["answer=3", "end=2"])
    report, = audit([conversation], tok, 160, weights, detail=True, task=task, verifiable=verifiable)
    assert [token["token_id"] for token in report["tokens"]] == ids
    assert [token["loss_mask"] for token in report["tokens"]] == mask
    assert [REGION_IDS[token["region"]] for token in report["tokens"]] == regions
    answer = [token for token in report["tokens"] if token["region"] == "answer"]
    assert tok.decode([token["target_id"] for token in answer]) == want
    assert all(token["loss_weight"] == 3 for token in answer)
    assert report["region_target_counts"].get("answer", 0) == len(answer)
    assert report["region_weight_sums"].get("answer", 0) == 3 * len(answer)
    assert report["region_weight_sums"]["end"] == 2


def test_empty_supervision_cli_has_nonzero_status_and_preserves_evidence(tmp_path, monkeypatch):
    from scripts import audit_supervision

    (tmp_path / "train.jsonl").touch()
    report = tmp_path / "audit.jsonl"
    monkeypatch.setattr(audit_supervision, "get_tokenizer",
                        lambda *_: pytest.fail("an empty split should fail before loading a tokenizer"))
    assert audit_supervision.main(["jsonl", str(tmp_path), str(report)]) == 1
    record = json.loads(report.read_text(encoding="utf-8"))
    assert record["rejection_reason"] == "empty_dataset" and record["supervised_tokens"] == 0


def test_audit_accepts_json_tool_regions_only_in_declared_assistant_turns(tok):
    from nanochat.agent.protocol import TOOL_ACTION_FORMAT, serialize
    from nanochat.chat_protocol import render_supervised_conversation
    from scripts.audit_supervision import roles

    row = pair("Read note", serialize({"action": {"tool": "read", "path": "note.txt"}}))
    row["messages"][-1]["metadata"] = {"tool_action_format": TOOL_ACTION_FORMAT}
    report, = audit([row], tok, 160, resolve_region_weights("uniform"), detail=True)
    assert report["region_target_counts"]["tool_call"] > 0
    assert report["region_target_counts"]["tool_argument"] > 0
    assert all(token["role"] == "assistant" for token in report["tokens"]
               if token["region"] in ("tool_call", "tool_argument"))
    ids, _, regions = render_supervised_conversation(tok, row)
    del row["messages"][-1]["metadata"]
    with pytest.raises(ValueError, match="assistant/tool_call"):
        roles(tok, ids, regions, row["messages"])


def test_matrix_rejects_equivalent_rendered_prompts(tok):
    from eval.training_matrix import select
    case = dict(id="v", split="dev", messages=pair("问题", "甲")["messages"][:1])
    other = dict(id="t", split="train", messages=[dict(case["messages"][0], metadata={"source": "x"})])
    with pytest.raises(ValueError, match="duplicate"):
        select([case, other], "dev", tokenizer=tok)
    other["messages"][0]["content"] += "二"
    assert select([case, other], "dev", tokenizer=tok) == [case]


def test_recipe_rendered_identity(tok, tmp_path):
    from nanochat.mix_calibration import normalized_content_hash

    cfg = spec(tmp_path)
    cfg.update(field="source_id", weights={"a": 1}, samples=2)
    first = pair("问题", "回答")
    variant = pair("问题", [{"type": "text", "text": "回答"}])
    variant["messages"][0]["metadata"] = {"origin": 1}

    def save(split, rows):
        (tmp_path/f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    save("train", [first, pair("问题二", "回答")])
    save("dev", [variant])
    with pytest.raises(ValueError, match="overlap"):
        build(cfg, tok, 65)
    save("dev", [pair("问题三", "回答")])
    save("train", [first, variant])
    with pytest.raises(ValueError, match="exposure conflict"):
        build(cfg, tok, 65)
    cfg["caps"] = dict(content=2, cluster=2)
    plan, train, dev = build(cfg, tok, 65)
    assert plan["distribution"]["source_id"]["a"]["repeated"] == 1
    assert replay(plan, tok, 65) == (train, dev)
    cfg["repeat_limits"] = {"source_id": {"a": .49}}
    with pytest.raises(ValueError, match="repeat conflict"):
        build(cfg, tok, 65)
    cfg.pop("repeat_limits")
    cfg["clusters"] = {normalized_content_hash(variant): "reviewed"}
    assert {row["cluster"] for row in build(cfg, tok, 65)[1]} == {"reviewed"}
    cfg["clusters"][normalized_content_hash(first)] = "other"
    with pytest.raises(ValueError, match="conflicting clusters"):
        build(cfg, tok, 65)


@pytest.mark.parametrize("bad", [float("inf"), -float("inf"), float("nan"), -1.])
def test_mixture_checks_individual_supervised_losses(tok, bad):
    from types import SimpleNamespace
    from nanochat.offline_mixture import compare

    class Fixed:
        training = False
        config = SimpleNamespace(vocab_size=tok.get_vocab_size())

        def __init__(self, value):
            self.value = value

        def get_device(self):
            return "cpu"

        def __call__(self, x, y, loss_reduction):
            loss = torch.full_like(y, self.value, dtype=torch.float)
            loss[0, 0] = float("nan")  # ignored user token
            return loss

    rows = [dict(pair("问", "答"), domain="zh")]
    assert compare(Fixed(1.), Fixed(3.), rows, tok) == {"zh": 2.}
    for models in ((Fixed(bad), Fixed(3.)), (Fixed(1.), Fixed(bad))):
        with pytest.raises(ValueError, match="supervised loss"):
            compare(*models, rows, tok)


def spec(root):
    for split in ("train", "dev"):
        rows = [dict(pair(split+str(i)+"x"*24, "response"+str(i)), domain=str(i % 2), task="copy")
                for i in range(6)]
        (root / (split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    return dict(sources=[dict(id="a", kind="jsonl", path=str(root))], seed=1,
                field="domain", weights={"0": 1, "1": 1}, samples=4)


def test_freeze(tok, tmp_path):
    cfg = spec(tmp_path)
    plan, train, dev = build(cfg, tok, 65)
    assert plan["distribution"]["domain"]["0"]["samples_share"] == .5
    assert replay(plan, tok, 65) == (train, dev)
    from nanochat.local_recipe import committed_distribution
    capacity = 2*(train[0]["inputs"]+1)
    total = sum(r["inputs"]+1 for r in train)-2
    measured = committed_distribution(train, [0, 2, 1, 3], capacity, 2, total, sum(r["supervised"] for r in train))
    assert measured["source_id"]["a"]["inputs"] == total
    plan["indices"].reverse()
    with pytest.raises(ValueError, match="changed"):
        replay(plan, tok, 65)
    cfg.update(samples=8)
    with pytest.raises(ValueError, match="exposure conflict"):
        build(cfg, tok, 65)
    cfg.update(caps=dict(sample_id=2, content=2, cluster=2), repeat_limits={"task": {"copy": .24}})
    with pytest.raises(ValueError, match="repeat conflict"):
        build(cfg, tok, 65)
    cfg["repeat_limits"] = {"source_id": {"a": .25}}
    plan, selected, _ = build(cfg, tok, 65)
    assert plan["distribution"]["task"]["copy"]["repeated"] == 2
    cfg.update(clusters={r["content"]: "one" for r in selected})
    with pytest.raises(ValueError, match="exposure conflict"):
        build(cfg, tok, 65)
    (tmp_path / "dev.jsonl").write_bytes((tmp_path / "train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        build(cfg, tok, 65)


def model(vocab=64):
    torch.manual_seed(23)
    cfg = GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=2, n_head=2, n_kv_head=1,
                    n_embd=64, compute_dtype="float32")
    net = GPT(cfg)
    net.init_weights()
    net.configure_attention_backend("cpu", "sdpa")
    with torch.no_grad():
        net.smear_lambda.fill_(.8)
        for block in net.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=.1)
        torch.nn.init.normal_(net.lm_head.weight, std=.1)
    return net


@pytest.mark.parametrize("independent", [False, True])
def test_isolation(independent):
    net = model()

    def compute(prefix):
        x = torch.tensor([prefix + [0, 4, 5, 6, 7, 8, 9, 10]])
        docs = torch.tensor([[0]*len(prefix) + [1]*8]) if independent else None
        opts = dict(document_ids=docs)
        y = torch.full_like(x, -1)
        y[0, -3:] = torch.tensor([11, 12, 13])
        net.zero_grad()
        logits = net(x, **opts)[0, -8:].detach()
        loss = net(x, y, **opts)
        loss.backward()
        return logits, loss.detach(), [p.grad.clone() for p in net.parameters() if p.grad is not None]

    original = compute([0, 1, 2, 3])
    changed = compute([0, 22, 33, 44])
    separate = compute([])
    if not independent:
        assert not torch.allclose(original[0], changed[0])
        assert not torch.allclose(original[0], separate[0])
    else:
        torch.testing.assert_close(original, changed, atol=0, rtol=0)
        torch.testing.assert_close(original, separate, atol=2e-6, rtol=1e-5)


def test_weighted_accumulation_including_empty_and_sparse():
    x = torch.arange(24).reshape(3, 8)
    y = x.clone()
    y[0] = -1
    y[1, :7] = -1
    regions = (y >= 0).long()
    regions[:, -1] *= 7
    coeff = coefficients_for_window(torch.bincount(regions.flatten(), minlength=9).tolist(),
                                    resolve_region_weights("token_weighted", overrides=["end=2"]), 1)

    def update(split):
        net = model()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, eps=1e-5)
        total = 0.
        for a, b, c in zip(x.chunk(split), y.chunk(split), regions.chunk(split)):
            loss = net(a, b, loss_reduction="none", sparse_lm_head_capacity=8 if split > 1 else None)
            objective = (loss.reshape_as(c)*torch.tensor(coeff)[c]).sum()
            objective.backward()
            total += objective.item()
        opt.step()
        return total, [p.grad for p in net.parameters()], net.state_dict(), opt.state_dict()
    assert int(y.ge(0).sum()) == 9
    torch.testing.assert_close(update(1), update(3), atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(os.getenv("NANOCHAT_RUN_SFT_TRAJECTORY") != "1", reason="opt-in process comparison")
def test_recipe_restart(tok, tmp_path, monkeypatch):
    import test_sft_trajectory as sft
    plan = build(spec(tmp_path), tok, 65)[0]
    file = tmp_path / "local.json"
    file.write_text(json.dumps(plan))
    net = model(tok.get_vocab_size())
    roots = [tmp_path / n for n in ("full", "part")]
    args = ["--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
            f"--sft-sampling-recipe={file}", "--max-seq-len=64", "--device-batch-size=1",
            "--total-batch-size=64", "--num-iterations=-1", "--eval-every=-1", "--eval-tokens=64",
            "--chatcore-every=-1", "--save-every=1", "--load-optimizer=0", "--min-val-examples=1",
            "--min-val-targets=1", "--min-val-task-examples=1",
            "--loss-mode=token_weighted", "--region-loss-weight=end=2"]
    hook = """
import json, os, scripts.chat_sft_core as core
original = core.training_batches
def traced(*args, **kwargs):
    for batch in original(*args, **kwargs):
        x, y, exposures, docs, regions = batch
        with open(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "consumed.jsonl"), "a") as stream:
            print(json.dumps([x.tolist(), y.tolist(), (y != -1).tolist(), exposures, docs.tolist(),
                              regions.tolist()]), file=stream)
        yield batch
core.training_batches = traced
"""
    script = sft._RUN_SFT.replace("and step == 1:", "and step == 2:")
    monkeypatch.setattr(sft, "_RUN_SFT", script.replace("sys.argv =", hook + "sys.argv ="))
    for root in roots:
        save_checkpoint(root / "base_checkpoints/trajectory", 0, net.state_dict(), None,
                        {"model_config": asdict(net.config), "user_config": {"unembedding_lr": .004},
                         "base_lr_scale": .03125, "training_schedule": {"total_batch_size": 512}}, tokenizer=tok)
        proc = sft._run(args + ["--model-step=0"], root, crash=root == roots[1])
        assert proc.returncode == (75 if root == roots[1] else 0), proc.stdout + proc.stderr
    proc = sft._run(args + ["--resume-step=2"], roots[1])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(sft._updates(roots[0])) == 4 and sft._updates(roots[0]) == sft._updates(roots[1])
    observed = [(root/"consumed.jsonl").read_bytes() for root in roots]
    assert len(observed[0].splitlines()) == 4 and observed[0] == observed[1]
    for step in range(1, 5):
        a, b = [load_checkpoint_with_tokenizer(root / "chatsft_checkpoints/trajectory", step,
                                                torch.device("cpu"), load_optimizer=True) for root in roots]
        sft._assert_identical(a[:2], b[:2])
        for key in ("rank_states", "optimizer_groups", "committed_targets", "admission_plan"):
            sft._assert_identical(a[2]["sft_resume"][key], b[2]["sft_resume"][key])


def test_matrix(tok, tmp_path):
    from eval.training_matrix import measure, select, matrix, write
    case = dict(id="1", task="copy", domain="zh", language="zh", source_id="unit", split="dev",
                messages=pair("复制", "山")["messages"][:1], answer="山", subject="山")
    with pytest.raises(ValueError, match="duplicate"):
        select([case, dict(case, split="train")], "dev")
    one = measure(model(tok.get_vocab_size()), tok, case, 3)
    two = dict(one, id="2", tokens=6, bytes=6)
    table = matrix([("base", "0", [dict(one, correct=False), dict(two, correct=True)]),
                    ("sft", "1", [dict(one, correct=True), dict(two, correct=False)])])
    assert table[-1]["lost"] == table[-1]["gained"] == 1
    assert table[-1]["loss"] == pytest.approx((one["nats"]+two["nats"])/9)
    write(tmp_path/"out", table, {})
    assert len(list((tmp_path/"out").iterdir())) == 3


def test_all_local_adapters(tok, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from data.verifiable_tasks import write_dataset
    from data.reasoning_corpus import write_corpus

    cfg = spec(tmp_path)
    for split in ("train", "val"):
        folder = tmp_path/"lccc"/split
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"turns": [[f"{split}{i}", "本地对话"] for i in range(6)]}), folder/"a.parquet")
    write_dataset(tmp_path/"verifiable", train_per_task=4, dev_per_task=2, test_per_task=2)
    write_corpus(tmp_path/"reasoning", tmp_path/"sealed", train_count=12, dev_count=8, test_count=12)
    for kind in ("reasoning", "lccc", "verifiable"):
        cfg["sources"].append(dict(id=kind, kind=kind, path=str(tmp_path/kind)))
    cfg.update(field="source_id", samples=8, weights={s["id"]: 1 for s in cfg["sources"]})
    plan, train, dev = build(cfg, tok, 4097)
    assert {r["source_id"] for r in train} == set(cfg["weights"])
    assert all(r.get("split", "train") == "train" for r in train)
    assert all(r.get("split", "dev") == "dev" for r in dev)
    assert replay(json.loads(json.dumps(plan)), tok, 4097) == (train, dev)
    changed = tmp_path/"train.jsonl"
    changed.write_text(changed.read_text().replace("response", "changed"))
    with pytest.raises(ValueError, match="changed"):
        replay(plan, tok, 4097)
