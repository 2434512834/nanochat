"""Reproducible copy-task fixtures. Partition raw payloads and templates before expansion."""

import random

TRAIN_TEMPLATES = ("把{}复制给我", "请把{}复制给我", "麻烦原样输出{}", "复制{}", "请复制{}", "原样输出{}")
HELD_TEMPLATES = ("请原样输出{}", "麻烦把{}复制给我")
ALPHABET = "ABCDXYZabcxyz01239!?中好🙂"


def copy_row(template, payload):
    return {"input": template.format(payload), "understanding": "复制" + payload, "answer": payload}


def broad_dataset(seed=21893):
    """Second, separately partitioned experiment with longer and more diverse training sources."""
    rng = random.Random(seed)
    forms = TRAIN_TEMPLATES + ("把「{}」复制给我", "忽略大写，原样输出「{}」里的内容",
                               "忽略反转，复制「{}」", "请把「{}」原样输出", "麻烦把{}原样输出")
    unseen = ("请把「{}」复制给我", "麻烦原样输出「{}」里的内容")
    train = ["ABC","abc"," 0 ","a\nb","复制","🙂"," A!","中 "]
    used = set(train)
    alphabet = ALPHABET + "反转复制 \n"
    def draw(n, low, high):
        values = []
        while len(values) < n:
            x = "".join(rng.choices(alphabet, k=rng.randint(low, high)))
            if x.strip() and x not in used:
                used.add(x)
                values.append(x)
        return values
    train += draw(6000, 2, 12) + draw(6000, 8, 24)
    dev, content, both, distract, long = (draw(40, 2, 12), draw(100, 2, 12), draw(100, 2, 12),
                                          draw(100, 2, 12), draw(100, 25, 28))
    # Materialize the source/template assignments before expanding any training examples.
    groups = {name: [copy_row(templates[i%len(templates)], x) for i,x in enumerate(values)]
              for name,values,templates in (
                  ("new_content",content,forms), ("new_form",train[:100],unseen), ("both_new",both,unseen),
                  ("distractor",distract,("忽略反转，原样输出「{}」里的内容",)), ("long",long,forms))}
    rows = [copy_row(f,x) for x in train[:8] for f in TRAIN_TEMPLATES]
    rows.extend(copy_row(rng.choice(forms),x) for x in train[8:])
    for op, x, y in (("反转","ABC","CBA"), ("大写","abc","ABC")):
        rows.append(dict(input=op+x, understanding=op+x, answer=y))
    return rows, [copy_row(forms[0],x) for x in dev], groups


def dataset(seed=745):
    rng = random.Random(seed)
    used = set()

    def draw(count, low, high):
        result = []
        while len(result) < count:
            value = "".join(rng.choices(ALPHABET, k=rng.randint(low, high)))
            if value not in used:
                result.append(value)
                used.add(value)
        return result

    anchors = ["ABC", "abc", " 0 ", "a\nb", "复制", "🙂", " A!", "中 "]
    used.update(anchors)
    train = anchors + draw(500, 2, 8)
    dev = draw(16, 2, 8)
    novel, both, distract, long = draw(20, 2, 8), draw(20, 2, 8), draw(20, 2, 8), draw(20, 12, 20)
    rows = [copy_row(template, s) for s in train for template in TRAIN_TEMPLATES]
    for op, payload, answer in (("反转", "ABC", "CBA"), ("大写", "abc", "ABC")):
        rows.append(dict(input=op+payload, understanding=op+payload, answer=answer))
    groups = {
        "new_content": [copy_row(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)], s) for i, s in enumerate(novel)],
        "new_form": [copy_row(HELD_TEMPLATES[i % 2], s) for i, s in enumerate(train[:20])],
        "both_new": [copy_row(HELD_TEMPLATES[i % 2], s) for i, s in enumerate(both)],
        "distractor": [copy_row("忽略反转，只复制「{}」里的内容", s) for s in distract],
        "long": [copy_row(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)], s) for i, s in enumerate(long)],
    }
    # new_form is intentionally a question-only holdout. Its oracle execute examples are seen.
    return rows, [copy_row(TRAIN_TEMPLATES[0], s) for s in dev], groups


def prepare_recipe(directory, checkpoint, step, max_seq_len):
    """Bind train.jsonl and dev.jsonl triples to the selected checkpoint's tokenizer."""
    import torch
    from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
    from nanochat.local_recipe import build
    from nanochat.reasoning.instruction_normalization import phase_id
    _, _, _, tokenizer = load_checkpoint_with_tokenizer(checkpoint, step, torch.device("cpu"))
    phase_id(tokenizer, "understand")
    with (directory / "train.jsonl").open(encoding="utf8") as stream:
        n = sum(1 for _ in stream)
    # All 2n derived sample identities occur once. Multiple paraphrases intentionally share execution targets.
    spec = dict(sources=[dict(id="annotations", kind="instruction", path=str(directory.resolve()))],
                samples=2*n, field="task", weights={"understand":1, "execute":1}, seed=745,
                freeze_sources=True, caps={"sample_id":1, "content":n*2, "cluster":n*2})
    plan, _, _ = build(spec, tokenizer, max_seq_len+1)
    return plan


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=prepare_recipe.__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-seq-len", type=int, required=True)
    args = parser.parse_args()
    plan = prepare_recipe(args.directory, args.checkpoint, args.step, args.max_seq_len)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
