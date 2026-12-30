from io import BytesIO

import pytest
import torch

from experiments.instruction_comparison.data import annotations, isolate_workbook_splits, read_workbook, validate_splits
from experiments.instruction_comparison.evaluation import answer_overlap, tokenizer_description
from experiments.instruction_comparison.training import WindowSampler, batch_slots, encode
from nanochat.reasoning.instruction_normalization import ARM_WEIGHTS, TASKS, supervision_rows
from nanochat.supervised_loss import task_ce_sums, task_window_coefficients
from tests.tokenizer_test_helpers import make_tokenizer


def test_report_distinguishes_seen_targets_and_inherited_vocab():
    rows = [{"answer": text} for text in ("ABC", "ABC", "abc", "ABC ")]
    assert answer_overlap(rows, [True, False, False, False], {"ABC"}) == {
        "seen_answer_n": 2, "seen_answer_correct": 1,
        "unseen_answer_n": 2, "unseen_answer_correct": 0,
    }
    token_info = dict(actual_vocab_size=5800, pretokenizer=None, understand_token_id=5798,
                      execute_token_id=5799, requested_vocab_size=None)
    assert "沿用父模型词表，实际词表 5800" in tokenizer_description(token_info)
    assert "None" not in tokenizer_description(token_info)
    assert "词表上限 32768" in tokenizer_description(dict(token_info, requested_vocab_size=32768))


@pytest.mark.parametrize("arm,expected", [("A",1.), ("B",3.), ("C",2.)])
def test_window_ce_and_averaged_distributed_gradient(arm,expected):
    ids = torch.tensor([2,0,-1,2,1,2,0,1,2,1,2])
    losses = torch.tensor([4.,1.,float("nan"),4.,2.,4.,1.,2.,4.,2.,4.], dtype=torch.float64,requires_grad=True)
    weights = ARM_WEIGHTS[arm]
    def objective(indices,world):
        scale = losses.new_tensor(task_window_coefficients([2,3,5], weights, world))
        return (task_ce_sums(losses[indices],ids[indices])*scale).sum()
    all_rows = torch.arange(len(ids))
    total = objective(all_rows,1)
    assert total.item() == pytest.approx(expected)
    # The second rank owns no direct targets. It participates in both microbatches.
    partial = [torch.tensor(i) for i in ([1,6,2], [4,7,9], [0,5,3], [10,8])]
    averaged = sum(objective(ix,2) for ix in partial)/2
    torch.testing.assert_close(total,averaged)
    reference = losses.new_tensor([0 if i<0 else weights[i]/[2,3,5][i] for i in ids])
    for value in (total,averaged):
        grad, = torch.autograd.grad(value,losses)
        torch.testing.assert_close(grad,reference)


def test_encoding_isolation_and_shift():
    tok = make_tokenizer().with_instruction_tokens()
    raw = dict(input="请把ABC复制给我",understanding="复制ABC",answer="ABC")
    rows = list(supervision_rows(raw,TASKS))
    assert "instruction_phase" not in rows[0] and rows[2]["messages"][0]["content"]=="复制ABC"
    slots = encode([raw],tok,TASKS,64)[0]
    x,y,t = batch_slots(slots[::-1],4,64,tok.get_bos_token_id())
    for i,row in enumerate(rows[::-1]):
        ids,mask = tok.render_conversation(row)
        assert x[i,:len(ids)-1].tolist() == ids[:-1]
        assert y[i,t[i]>=0].tolist() == [v for v,keep in zip(ids,mask) if keep]
        assert t[i,t[i]>=0].unique().tolist() == [TASKS.index(row["task"])]
    assert torch.equal(t==-1,y==-1)
    assert t[-1].eq(-1).all()


def test_missing_tasks_weights_and_epoch_tail():
    with pytest.raises(ValueError,match="Missing execute"):
        task_window_coefficients([4,3,0],ARM_WEIGHTS["C"])
    for weights in ((-.1,.5,.6),(0,.5,.4),(float("nan"),0,1)):
        with pytest.raises(ValueError):
            task_window_coefficients([1,2,3],weights)
    sampler = WindowSampler(5,42,0)
    first = sampler.draw(3)
    second = sampler.draw(3)
    assert len(set(first+second[:2])) == 5
    assert WindowSampler(5,42,3).draw(3)==second


def test_raw_split_guards():
    record = dict(input="请复制ABC",understanding="复制ABC",answer="ABC",template_id="t1")
    other = dict(record,input="抄写ABC",template_id="t2")
    validate_splits({"train":[record],"blind/new_form":[other]})
    with pytest.raises(ValueError,match="content"):
        validate_splits({"train":[record],"blind/both_new":[other]})
    with pytest.raises(ValueError,match="template"):
        validate_splits({"train":[record],"blind/new_form":[dict(other,template_id="t1")]})
    with pytest.raises(ValueError,match="Conflicting direct"):
        validate_splits({"train":[record,dict(record,answer="D",understanding="复制D")]})


def test_workbook_keeps_test_and_isolates_literal_copy_targets():
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.active.title = "说明"
    for title in ("训练集_2", "验证集_2", "测试集_1"):
        sheet = workbook.create_sheet(title)
        sheet.append(("输入", "理解", "输出"))
        sheet.append(("请原样输出：=A$!", "复制=A$!", "=A$!"))
        if title != "测试集_1":
            sheet.append(("请复制：" + title, "复制" + title, title))
    stream = BytesIO()
    workbook.save(stream)
    splits, excluded = isolate_workbook_splits(read_workbook(stream.getvalue()))
    assert excluded == {"train": [2], "dev": [2], "test": []}
    records = {name: annotations(raw) for name, raw in splits.items()}
    assert records["test"][0]["answer"] == "=A$!"
    validate_splits({name: records[name] for name in ("train", "dev", "test")})


def test_jieba_regex_snapshot_preserves_text_and_phase_tokens():
    jieba = pytest.importorskip("jieba")
    from nanochat.tokenizer import RustBPETokenizer

    texts = ["研究生命起源 123\r\n", "复制ABC🙂\t", "  ", ""]
    tok = RustBPETokenizer.train_from_iterator(iter(texts * 4), 400, jieba=True).with_instruction_tokens()
    restored = RustBPETokenizer.from_snapshot_bytes(tok.to_snapshot_bytes(), expected_vocab_size=tok.get_vocab_size())
    assert tok.get_vocab_size() < 402
    assert restored.encode(texts) == tok.encode(texts)
    pieces = list(jieba.cut(texts[0], HMM=False))
    assert len(pieces) > 1
    assert restored.encode(texts[0]) == [token for piece in pieces for token in restored.enc.encode_ordinary(piece)]
    assert [restored.decode(ids) for ids in restored.encode(texts)] == texts
    assert restored.encode_special("<|understand|>") not in restored.encode("<|understand|>")
    understanding = list(supervision_rows({"input": texts[0], "understanding": "复制ABC", "answer": "ABC"}))[0]
    assert restored.render_conversation(understanding)[0][1] == restored.encode_special("<|understand|>")


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_comparison_always_uses_original_question(arm, tmp_path, monkeypatch):
    import json
    from io import StringIO
    from types import SimpleNamespace
    from experiments.instruction_comparison import evaluation

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf8")
    contract = dict(manifest=evaluation.sha(manifest_path.read_bytes()), arm=arm, steps=1)
    meta = dict(instruction_comparison=dict(contract=contract), checkpoint_id="fake")
    monkeypatch.setattr(evaluation, "resolve_precision_policy", lambda *_: None)
    monkeypatch.setattr(evaluation, "build_model", lambda *_, **__: (object(), object(), meta))
    monkeypatch.setattr(evaluation, "Engine", lambda *_: object())
    calls = []

    def predict(engine, question, budget, chunk):
        calls.append((question, budget, chunk))
        return dict(status="finished", content="ABC")

    monkeypatch.setattr(evaluation, "direct", predict)
    args = SimpleNamespace(run=tmp_path, steps=1, device="cpu", answer_budget=8, repeats=2)
    row = dict(input="请原样复制ABC", understanding="复制ABC", answer="ABC")
    stream = StringIO()
    rows, actual_contract = evaluation.evaluate_arm(args, {}, {"dev": [row]}, arm, stream, set())
    assert actual_contract == contract
    assert rows[0]["route"] == "direct" and rows[0]["accuracy"] == 1.0
    assert json.loads(stream.getvalue())["actual"]["content"] == "ABC"
    # One warm-up, the scored request and two independent timing requests.
    # Every request must use the original question, not the generated text or label.
    assert calls == [(row["input"], 8, None)] * 4
