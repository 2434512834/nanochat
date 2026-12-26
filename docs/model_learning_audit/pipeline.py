import contextlib
import io
from unittest.mock import patch

from nanochat.engine import KVCache
from data.zh_skills.free import responses
from scripts import chat_cli
from runner import (
    resolve_precision_policy,
    GPT,
    DEVICE,
    END,
    O,
    build_model,
    encode,
    splits,
    assess,
    torch,
    json,
    load,
)


def diff(a, b):
    return {
        "max": (a - b).abs().max().item(),
        "same": bool((a.argmax(-1) == b.argmax(-1)).all()),
    }


@torch.no_grad()
def trace(source, step, query, answer):
    if source == "sft1":
        m, t = load("800")
    else:
        m, t, _ = build_model(
            O.parent / source,
            step,
            DEVICE,
            "eval",
            attention_backend="sdpa",
            precision_policy=resolve_precision_policy(DEVICE, "float32"),
        )
    stop = t.encode_special(END)
    seq, labels, prefix, _ = encode(t, (query, answer))
    x = torch.tensor([seq], device=DEVICE)
    m.train()
    teacher = m(x)[0].float()
    m.eval()
    full = m(x)[0].float()
    naked = torch.cat(
        [m(x[:, : i + 1], logits_mode="last")[0] for i in range(len(seq))]
    )
    cache = KVCache(1, 8, len(seq), 64, 4, DEVICE, torch.float32)
    cached = torch.cat([m(x[:, i : i + 1], kv_cache=cache)[0] for i in range(len(seq))])
    pad = torch.nn.functional.pad(x, (0, 7), value=t.get_bos_token_id())
    padded = m(pad)[0, : x.size(1)]
    probs = teacher.softmax(-1)
    table = []
    for i, (v, y) in enumerate(zip(seq, labels)):
        pred = int(teacher[i].argmax())
        target = seq[i + 1] if i + 1 < len(seq) else stop
        assert y in (-100, target)
        table.append(
            dict(
                pos=i,
                id=v,
                text=t.decode([v]),
                label=y,
                true_next=target,
                active=y != -100,
                visible=[0, i],
                pred=pred,
                token=t.decode([pred]),
                p_next=float(probs[i, target]),
                p_end=float(probs[i, stop]),
            )
        )
    result = dict(
        query=query,
        answer=answer,
        prefix=prefix,
        table=table,
        eval=diff(teacher, full),
        nocache=diff(teacher, naked),
        cache=diff(teacher, cached),
        padded=diff(teacher, padded),
    )
    original = GPT.forward
    seen = []

    def tapped(model, idx, *a, **kw):
        raw = original(model, idx, *a, **kw)
        if isinstance(raw, torch.Tensor) and raw.ndim == 3 and raw.shape[-1] == 8192:
            seen.append((idx[0].tolist(), raw[0, -1].float().clone()))
        return raw

    for name in ["free", "cli"]:
        seen.clear()
        with patch.object(GPT, "forward", tapped):
            if name == "free":
                decoded = next(
                    responses(
                        m,
                        t,
                        [
                            dict(
                                task_id="sample",
                                messages=[{"role": "user", "content": query}],
                            )
                        ],
                        DEVICE,
                        16,
                    )
                )
            else:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = chat_cli.main(
                        [
                            "-i",
                            "sft",
                            "-g",
                            source,
                            "-s",
                            str(step),
                            "-p",
                            query,
                            "--attention-backend",
                            "sdpa",
                            "--inference-dtype",
                            "float32",
                            "--device-type",
                            "cuda",
                            "-t",
                            "0",
                            "-m",
                            "16",
                            "--enable-tools",
                            "0",
                            "--json",
                        ]
                    )
                assert rc in (None, 0)
                decoded = json.loads(buf.getvalue().strip().splitlines()[-1])
        checks = []
        history = []
        for ids, logits in seen:
            history = ids if len(ids) > 1 else history + ids
            if len(history) > len(seq) or seq[: len(history)] != history:
                break
            checks.append(diff(teacher[len(history) - 1], logits))
        result[name] = dict(
            decoded=decoded,
            calls=len(seen),
            checks=checks,
            prefix=seen[0][0],
            matches=seen[0][0] == prefix,
        )
    return result


if __name__ == "__main__":
    reports = {}
    for key in ("native", "native_control"):
        for step in (240, 480):
            m, t, meta = build_model(
                O.parent / key,
                step,
                DEVICE,
                "eval",
                attention_backend="sdpa",
                precision_policy=resolve_precision_policy(DEVICE, "float32"),
            )
            r = {k: assess(m, t, v) for k, v in splits(t, "copy", 128).items()}
            reports[key + str(step)] = r
            print(key, step, r["train"]["correct"], r["train"]["empty"])
    (O / "native.json").write_text(json.dumps(reports, ensure_ascii=False))
    results = {}
    for source, step, q, a in [
        ("sft1", 800, "请复制123", "123"),
        ("native", 480, "原样复制：a0d", "a0d"),
    ]:
        results[source] = trace(source, step, q, a)
        (O / "pipeline.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
