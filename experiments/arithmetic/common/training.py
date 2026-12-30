"""Optimizer and update mechanics; loss and sampling remain experiment-specific."""

import torch
import torch.nn.functional as F

from nanochat.training_routes.mixed_optimizer import mixed_optimizer


def encode_supervised(tokenizer, prompt, answer, bos, eos, context):
    """Tokenize independently at the prompt/completion boundary and supervise the real EOS."""
    prefix = tokenizer.encode(prompt)
    completion = tokenizer.encode(answer)
    if tokenizer.decode(prefix) != prompt or tokenizer.decode(completion) != answer:
        raise ValueError("Arithmetic tokenizer did not round-trip the example")
    vocabulary_size = tokenizer.get_vocab_size()
    if not prefix or not completion or any(
        not 0 <= token < vocabulary_size or token in (bos, eos) for token in (*prefix, *completion)
    ):
        raise ValueError("Arithmetic prompt or completion contains an invalid or reserved token")
    inputs = [bos, *prefix, *completion]
    if len(inputs) > context:
        raise ValueError(f"Arithmetic training example needs {len(inputs)} input tokens, context is {context}")
    return inputs, [-1] * len(prefix) + [*completion, eos]


def supervised_batch(examples, pad_token, device):
    """Right padding follows the target convention used by production training."""
    if not examples:
        raise ValueError("Arithmetic batch needs at least one example")
    length = max(len(inputs) for inputs, _ in examples)
    inputs = torch.tensor([row + [pad_token] * (length - len(row)) for row, _ in examples], device=device)
    labels = torch.tensor([row + [-1] * (length - len(row)) for _, row in examples], device=device)
    return inputs, labels


def supervised_loss(model, inputs, labels):
    return F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten(), ignore_index=-1)


@torch.inference_mode()
def teacher_forced(model, examples, pad_token, device, batch_size=64):
    model.eval()
    exact, correct, count = [], 0, 0
    for start in range(0, len(examples), batch_size):
        x, y = supervised_batch(examples[start:start + batch_size], pad_token, device)
        supervised = y.ne(-1)
        hits = model(x).argmax(-1).eq(y)
        correct += (hits & supervised).sum().item()
        count += supervised.sum().item()
        exact.extend((hits | ~supervised).all(1).tolist())
    if not count:
        raise ValueError("Teacher-forced evaluation needs supervised tokens")
    return exact, {"teacher_forced_token_accuracy": correct / count,
                   "teacher_forced_trace_exact_match": sum(exact) / len(exact),
                   "teacher_forced_supervised_tokens": count}


def optimizer(model, lr, *, steps=None, eta_min=None):
    opt = mixed_optimizer(model, lr=lr)
    if steps is None:
        return opt, None
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)


def update(model, opt, loss, *, scheduler=None, clip=1.0):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    opt.step()
    if scheduler is not None:
        scheduler.step()
