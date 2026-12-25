"""One independent, fixed-seed GPU run. Only the measured window contributes timings."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from nanochat.chat_protocol import render_complete_supervised_prefix
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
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
        docs = torch.tensor(batch.document_ids)[:, :-1]
        size = sum(len(tok.decode_single_token_bytes(i)) for i in y[y >= 0].tolist() if i != eos)
        yield (ids[:, :-1], y, docs), int((docs >= 0).sum()), int((y >= 0).sum()), size


@torch.no_grad()
def evaluate(model, tok, items, options):
    model.eval()
    eos = tok.encode_special("<|assistant_end|>")
    text_nats = nats = count = size = correct = subjects = ended = repeats = 0
    for batch, _, labels, byte_count in batches(tok, items):
        x, y, docs = (t.cuda() for t in batch)
        losses = model(x, y, loss_reduction="none", **options(docs)).reshape_as(y)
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


def run(arm, path):
    torch.manual_seed(74)
    digest = hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest()
    tok = RustBPETokenizer.from_directory(path, expected_sha256=digest)
    train, dev = corpus()
    random.Random(25).shuffle(train)
    pool = list(batches(tok, train))
    model = GPT(GPTConfig(sequence_len=96, vocab_size=tok.get_vocab_size(), n_layer=2,
                          n_head=2, n_kv_head=2, n_embd=128, compute_dtype="bfloat16",
                          ffn_activation="swiglu")).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    opt = model.setup_optimizer(matrix_lr=.008, embedding_lr=.02, unembedding_lr=.003, scalar_lr=.05)

    def options(docs):
        return dict(document_ids=docs if arm != "A" else None, reset_document_positions=arm == "C")

    events = []
    inputs = targets = 0
    for step in range(200):
        if step == 100:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batch, tokens, labels, _ = pool[step % len(pool)]
        before, ready, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        before.record()
        x, y, docs = (t.cuda(non_blocking=True) for t in batch)
        ready.record()
        opt.zero_grad(set_to_none=True)
        loss = model(x, y, loss_reduction="sum", **options(docs)) / labels
        loss.backward()
        opt.step()
        done.record()
        if step >= 100:
            inputs += tokens
            targets += labels
            events.append((before, ready, done))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = dict(arm=arm, tokenizer=digest, vocab=tok.get_vocab_size(), input_s=inputs/elapsed,
                  supervised_s=targets/elapsed, step_ms=elapsed*10,
                  data_ms=sum(a.elapsed_time(b) for a, b, _ in events)/100,
                  compute_ms=sum(b.elapsed_time(c) for _, b, c in events)/100,
                  allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    result.update(evaluate(model, tok, dev, options))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices="ABC")
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    run(args.arm, args.tokenizer)
