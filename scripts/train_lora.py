"""Fine-tune a formal Nanochat checkpoint on JSONL conversations with LoRA.

Each row contains a messages array in Nanochat's native chat format.
The output is an adapter bound to the selected base checkpoint and tokenizer.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, load_model
from nanochat.lora import DEFAULT_TARGETS, TARGETS, attach, save_adapter
from nanochat.training_routes.admission import parse_training_row


def _examples(path, tokenizer, max_seq_len):
    with Path(path).open("rb") as data:
        for line_number, row in enumerate(data, 1):
            if not row.strip():
                continue
            try:
                ids, mask, _ = tokenizer.render_supervised_conversation(parse_training_row(row))
                if len(ids) - 1 > max_seq_len:
                    raise ValueError(f"conversation needs {len(ids) - 1} input tokens, limit is {max_seq_len}")
                targets = [token if supervised else -1 for token, supervised in zip(ids[1:], mask[1:])]
                if not any(token != -1 for token in targets):
                    raise ValueError("conversation has no supervised assistant tokens")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield ids[:-1], targets


def train(source, model_tag, data, output, *, step=None, device="cpu", rank=8, alpha=16,
          targets=DEFAULT_TARGETS, learning_rate=2e-4, epochs=1, max_seq_len=None, seed=42):
    if type(epochs) is not int or epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs and learning rate must be positive")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    device = torch.device(device)
    torch.manual_seed(seed)
    model, tokenizer, metadata = load_model(
        source, device, "eval", model_tag=model_tag, step=step, purpose="inference",
    )
    train_len = model.config.sequence_len
    max_seq_len = train_len if max_seq_len is None else max_seq_len
    if type(max_seq_len) is not int or not 1 <= max_seq_len <= train_len:
        raise ValueError(f"max_seq_len must be between 1 and {train_len}")
    adapters = attach(model, rank=rank, alpha=alpha, targets=targets)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    model.train()
    updates = 0
    for _ in range(epochs):
        epoch_updates = 0
        for tokens, targets_row in _examples(data, tokenizer, max_seq_len):
            x = torch.tensor([tokens], device=device)
            y = torch.tensor([targets_row], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(x, targets=y)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite LoRA training loss at update {updates + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_updates += 1
            updates += 1
        if not epoch_updates:
            raise ValueError("LoRA data has no usable conversations")
    save_adapter(output, adapters, metadata=metadata, rank=rank, alpha=alpha, targets=targets, updates=updates)
    return dict(checkpoint_id=metadata["checkpoint_id"], trainable_parameters=sum(p.numel() for p in parameters),
                updates=updates, last_loss=loss.item(), adapter=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=CHECKPOINT_FAMILIES, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--seed", type=int, default=42)
    try:
        print(json.dumps(train(**vars(parser.parse_args(argv))), allow_nan=False))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
