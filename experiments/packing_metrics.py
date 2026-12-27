"""Continuous causal evaluation helpers for the width and mixture probe."""
import math
import random

import torch

from nanochat.chat_protocol import render_complete_supervised_prefix
from scripts.chat_sft_core import ConversationPacker


def example(domain, text):
    turns = ["复制" + text, text] if domain == "copy" else ["我叫" + text, "好的", "我叫什么", text]
    return {"messages": [{"role": ("user", "assistant")[i % 2], "content": value}
                         for i, value in enumerate(turns)]}


def corpus():
    names = [x + y for x in "赵钱孙李周吴郑王陈杨" for y in "青红云雨山海星月明华"]
    rng = random.Random(312)
    rng.shuffle(names)
    return [[(d, n) for n in part for d in ("copy", "name")] for part in (names[:80], names[80:])]


def batches(tok, items, length=96):
    eos = tok.encode_special("<|assistant_end|>")
    packer = ConversationPacker([example(*i) for i in items],
                                lambda c: render_complete_supervised_prefix(tok, c, length + 1, eos),
                                tok.get_bos_token_id(), length + 1, 2, buffer_size=8)
    for batch in packer:
        ids = torch.tensor(batch.rows)
        y = ids[:, 1:].masked_fill(~torch.tensor(batch.masks, dtype=torch.bool)[:, 1:], -1)
        size = sum(len(tok.decode_single_token_bytes(i)) for i in y[y >= 0].tolist() if i != eos)
        yield ids[:, :-1], y, int((y >= 0).sum()), size


@torch.no_grad()
def evaluate(model, tok, items):
    model.eval()
    eos = tok.encode_special("<|assistant_end|>")
    text_nats = nats = count = size = correct = subjects = ended = repeats = 0
    for x, y, labels, byte_count in batches(tok, items):
        x, y = x.cuda(), y.cuda()
        losses = model(x, y, loss_reduction="none").reshape_as(y)
        nats += losses.double().sum().item()
        text_nats += losses[(y >= 0) & (y != eos)].double().sum().item()
        count += labels
        size += byte_count

    for domain, value in items:
        ids, mask, _, _ = render_complete_supervised_prefix(tok, example(domain, value), 97, eos)
        start = len(ids) - 1 - ids[::-1].index(tok.encode_special("<|assistant_start|>"))
        prompt = ids[:start + 1]
        response = []
        for _ in range(12):
            pred = int(model(torch.tensor([prompt + response], device="cuda"))[0, -1].argmax())
            if pred == eos:
                ended += 1
                break
            response.append(pred)
        text = tok.decode(response)
        correct += int(text == value and pred == eos)
        subjects += int(value in text)
        repeats += int(any(text[i:i+2] == text[i+2:i+4] for i in range(len(text)-3)))
    return dict(loss=nats/count, bpb=text_nats/(size * math.log(2)), em=correct/len(items),
                subject=subjects/len(items), eos=ended/len(items), repeat=repeats/len(items))
