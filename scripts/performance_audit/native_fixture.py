"""Build tiny verified DPO and RLVR inputs for profiling the native entrypoints."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.rollout import prompt
from nanochat.training_routes.encoding import encode_row


@torch.no_grad()
def warm_readout(model, tokenizer, rows):
    # Make both correct and incorrect answers likely with real sampling, rather
    # than mocking generation or changing the verifier in a training process.
    answers = [tokenizer.encode(str(number))[0] for number in (2, 3)]
    stop = tokenizer.encode_special("<|assistant_end|>")
    states, scores = [], []
    for row in rows:
        prefix = list(prompt(next(encode_row(row, "rlvr", tokenizer, model.config.sequence_len))))
        for suffix in ([], *([token] for token in answers)):
            hidden = model(torch.tensor([prefix + suffix]), logits_mode="hidden")[0, -1]
            desired = torch.full((model.config.vocab_size,), -8., dtype=torch.float64)
            if suffix:
                desired[stop] = 7.
            else:
                desired[answers] = torch.tensor([6.2, 6.0], dtype=desired.dtype)
            states.append(hidden.double())
            scores.append(desired)
    weight = torch.linalg.lstsq(torch.stack(states), torch.stack(scores), driver="gelsd").solution.T
    model.lm_head.weight[:weight.size(0)].copy_(weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        from tokenizer_test_helpers import make_tokenizer
    except ImportError as error:
        parser.error(f"add tests to PYTHONPATH to reuse the verified repository fixture ({error})")
    args.directory.mkdir(parents=True, exist_ok=False)
    tok = make_tokenizer()
    torch.manual_seed(42026)
    config = GPTConfig(sequence_len=64, vocab_size=tok.get_vocab_size(), n_layer=1,
                       n_head=2, n_kv_head=1, n_embd=128, embedding_precision="C", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    splits = {
        "train": {"prompt": "The arithmetic training question: 1+1?", "answer": "2"},
        "validation": {"prompt": "A separate held out question: 4/2?", "answer": "2"},
    }
    warm_readout(model.eval(), tok, splits.values())
    save_checkpoint(args.directory / "source", 0, model.state_dict(), None, bind_model_config(config),
                    tokenizer=tok)
    for split, row in splits.items():
        preference = dict(prompt=row["prompt"], chosen="2", rejected="3")
        for stage, data in (("rlvr", row), ("dpo", preference)):
            (args.directory / f"{stage}-{split}.jsonl").write_text(
                json.dumps(data) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
