"""Offline two-process Gloo Qwen training and exact restart check."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from nanochat.checkpoint_manager import build_model, load_model_from_dir
from nanochat.qwen_runtime import training_state


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root/"tiny"
        torch.manual_seed(8)
        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                          attention_dropout=.1, bos_token_id=1, eos_token_id=2)
        Qwen3ForCausalLM(cfg).save_pretrained(source)
        tokenizer = Tokenizer(models.WordLevel({"?": 0, "<b>": 1, "<e>": 2, "甲": 3, "乙": 4}, unk_token="?"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<e>", bos_token="<b>",
                                unk_token="?").save_pretrained(source)
        for split, dialogues in (("train", [["甲", "乙"], ["乙", "乙"]]),
                                 ("valid", [["乙", "甲"], ["甲", "甲"]])):
            (root/f"LCCC-base_{split}.json").write_text(json.dumps(dialogues * 1600))
        args = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                "-m", "scripts.base_train", "--qwen", "--device", "cpu", "--model", str(source),
                "--data", tmp, "--steps", "3", "--train-batches", "5", "--batch-size", "2"]
        full, resumed = root/"full", root/"resumed"
        env = dict(os.environ, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        subprocess.run([*args,"--output",full,"--save-every","1"], env=env, check=True, timeout=180)
        subprocess.run([*args,"--output",resumed,"--resume",full/"step-1"], env=env, check=True, timeout=180)
        a, _, meta = load_model_from_dir(full, "cpu", "eval")
        b, _, _ = build_model(resumed, 3, "cpu", "eval")
        assert meta["step"] == 3 and meta["world_size"] == 2
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        for key in ("optimizer", "workers"):
            torch.testing.assert_close(training_state(full/"step-3")[key],
                                       training_state(resumed/"step-3")[key], rtol=0, atol=0)
        assert (full/"metrics-0.jsonl").read_text().splitlines()[1:] == (resumed/"metrics-1.jsonl").read_text().splitlines()
        print("DDP resume verified")


if __name__ == "__main__":
    main()
