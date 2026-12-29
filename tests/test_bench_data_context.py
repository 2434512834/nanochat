import torch

from scripts.bench_data_context import recall_probe


class Recorder:
    def __init__(self):
        self.inputs = []

    def eval(self):
        return self

    def __call__(self, tokens, *, logits_mode):
        assert logits_mode == "last"
        self.inputs.append(tokens.clone())
        return torch.zeros(1, 1, 64, device=tokens.device)


def test_recall_probe_uses_matching_keys_and_independent_seeds():
    model = Recorder()
    fixed = recall_probe(model, 128, torch.device("cpu"), seed=43)
    repeated = recall_probe(model, 128, torch.device("cpu"), seed=43)
    held_out = recall_probe(model, 128, torch.device("cpu"), seed=917)
    assert fixed == repeated
    assert [(x["key"], x["expected"]) for x in fixed] != [
        (x["key"], x["expected"]) for x in held_out]
    for record, tokens in zip(fixed, model.inputs[:3]):
        offset = record["offset"]
        assert tokens[0, offset:offset + 3].tolist() == [63, record["key"], record["expected"]]
        assert tokens[0, -2:].tolist() == [63, record["key"]]
