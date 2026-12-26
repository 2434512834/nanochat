import pytest
import torch
from multimodal_cases import charts, pictures, roundtrip

from nanochat.multimodal.objectives import Recognizer, edit_distance
from nanochat.multimodal.vision import Encoder
from nanochat.multimodal.vision.processor import process_question


@pytest.mark.parametrize("task", ["ocr", "vqa", "chart", "classification"])
def test_vision_entry(tmp_path, task, monkeypatch, capsys):
    rows = charts(tmp_path) if task == "chart" else pictures(tmp_path)
    if task == "vqa":
        for row in rows:
            row["question"] = "图中显示什么字母？"
    roundtrip(tmp_path, "vision", task, rows, monkeypatch, capsys)


def test_question_padding_differentiation_and_ctc():
    encoder = Encoder()
    x = torch.randn(1, 3, 32, 32)
    q = process_question("一")[None, :]
    tokens = encoder(x, q)
    torch.testing.assert_close(tokens, encoder(x, torch.nn.functional.pad(q, (0, 3))))
    assert not torch.equal(tokens, encoder(x, process_question("二")[None, :]))
    assert len(process_question("a" * 512)) == 512
    for value in ("a" * 513, "", None):
        with pytest.raises(ValueError):
            process_question(value)
    with pytest.raises(ValueError):
        encoder(x, torch.tensor([[1, 0, 1]]))
    head = Recognizer(encoder, "ocr", ["", "甲", "乙"])
    logits = torch.eye(3)[[1, 1, 0, 1, 2]].unsqueeze(0)
    assert head.decode(logits) == "甲甲乙"
    assert edit_distance("甲乙", "甲甲乙") == 1
    with pytest.raises(ValueError):
        head.loss(logits[:, :2], "甲甲")


def test_ctc_shortest_alignment_loss_and_gradient():
    head = Recognizer(Encoder(), "ocr", ["", "甲", "乙"])
    logits = torch.tensor([[[1.0, 2.0, -1.0], [0.0, 3.0, 1.0], [1.0, 2.0, 3.0]]], requires_grad=True)
    # Two identical glyphs in three time steps have exactly one legal alignment.
    actual = head.loss(logits, "甲甲")
    reference = -logits.log_softmax(-1)[0, [0, 1, 2], [1, 0, 1]].sum() / 2
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(reference, logits)[0]
    )
