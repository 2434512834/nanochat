import json
import random

import pytest
import torch

from nanochat.common import safe_torch_load
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.post_training.process_reward import ProcessStepBatch, load_process_reward_model_checkpoint
from scripts.prm import chat_prm
from tasks.prm import prm_eval


def test_prm_numbered_checkpoint_replays_updates_exactly(tmp_path, monkeypatch):
    def load_model(*args, **kwargs):
        model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16))
        model.init_weights()
        return model, None, {}

    def make_batch(tokenizer, examples, *, device, **kwargs):
        tokens = torch.tensor([
            [int(row["id"].split(":")[0]) + 1, random.randrange(1, 16), torch.randint(1, 16, ()).item()]
            for row in examples
        ], device=device)
        return ProcessStepBatch(
            tokens, tokens, torch.tensor([row["label"] for row in examples], device=device),
            torch.full((len(examples),), tokens.size(1), device=device),
        )

    monkeypatch.setattr(chat_prm, "load_model", load_model)
    monkeypatch.setattr(chat_prm, "build_process_step_batch", make_batch)
    monkeypatch.setattr(prm_eval, "build_process_step_batch", make_batch)
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({
        "id": str(i), "prompt": f"Train prompt {i}", "steps": [{"text": "check", "label": i % 2}],
    }) + "\n" for i in range(3)), encoding="utf-8")
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps({
        "id": "4", "prompt": "Validation prompt", "steps": [{"text": "check", "label": 1}],
    }) + "\n", encoding="utf-8")
    full = tmp_path / "full.pt"
    resumed = tmp_path / "resumed.pt"
    args = [
        "--device-type", "cpu", "--process-train", str(train), "--process-val", str(val),
        "--examples-per-step", "2", "--device-batch-size", "1", "--num-iterations", "3",
        "--save-every", "1",
    ]
    chat_prm.main([*args, "--output", str(full)])
    numbered = tmp_path / "full_000001.pt"
    chat_prm.main([*args, "--resume-from", str(numbered), "--output", str(resumed)])
    first, second = (safe_torch_load(path, map_location="cpu") for path in (full, resumed))
    for field in ("gpt_state_dict", "process_head_state_dict", "optimizer_state_dict", "metrics"):
        torch.testing.assert_close(first[field], second[field], rtol=0, atol=0)
    assert first["step"] == second["step"] == 3
    model, metadata = load_process_reward_model_checkpoint(resumed, "cpu")
    assert not model.training and "optimizer_state_dict" not in metadata

    train.write_text(train.read_text(encoding="utf-8").replace("Train", "Changed"), encoding="utf-8")
    with pytest.raises(ValueError, match="train_data_identity"):
        chat_prm.main([*args, "--resume-from", str(numbered), "--output", str(resumed)])
