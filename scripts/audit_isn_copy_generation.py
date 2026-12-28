"""Trace logits and selected IDs at the existing greedy samplers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import torch

import nanochat.engine as engine_module
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from experiments.instruction_comparison.evaluation import direct

ROOT = Path("outputs/isn_copy_char_all_dense6")
OUT = Path("outputs/isn_copy_phase2")
QUESTIONS = ("把ABC复制给我", "请把ABC复制给我")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def run(output):
    device = torch.device("cuda")
    result = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "checkpoints": {}, "cases": []}
    roots = {"BASE250": (ROOT/"base_checkpoints/copy_base", 250),
             "BASE500": (ROOT/"base_checkpoints/copy_base", 500),
             **{arm: (ROOT/"comparison"/arm, 1000) for arm in "ABC"}}
    for arm, (root, step) in roots.items():
        model, tok, meta = build_model(root, step, device, "eval", attention_backend="sdpa",
                                       precision_policy=resolve_precision_policy(device, "bfloat16"))
        special = {name: tok.encode_special(name) for name in tok.get_special_tokens()}
        eos = special["<|assistant_end|>"]
        assert tok.encode(["ABC", "ACB"]) == [[65, 66, 67], [65, 67, 66]]
        assert [tok.decode_single_token_bytes(i) for i in (65, 66, 67)] == [b"A", b"B", b"C"]
        assert tok.decode(tok.encode("🪼")) == "🪼"
        result["checkpoints"][arm] = {"id": meta["checkpoint_id"],
            "sha256": sha(root/f"model_{step:06}.pt"),
            "tokenizer_sha256": hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
            "special": special}
        if arm not in "AB":
            continue
        engine = engine_module.Engine(model, tok)
        runtime = InstructionRuntime(engine, "two-pass-gpu-resident", sampler="cuda-graph", prefill_chunk_size=32)
        for question in QUESTIONS:
            for budget in (88, 8, 16, 32, 48, 64):
                traces = {"direct": [], "understand": [], "execute": [], "gold_execute": []}

                def record(phase, logits, token):
                    logits = logits.detach().float().flatten().cpu()
                    token = int(token.item())
                    data = tok.decode_single_token_bytes(token)
                    traces[phase].append({"position": len(traces[phase]), "selected": token,
                        "bytes_hex": data.hex(), "character": data.decode("utf-8", errors="replace"),
                        "top10": logits.topk(10).indices.tolist(),
                        "eos_probability": float(logits.softmax(0)[eos]), "logits": logits.tolist()})

                original = engine_module._sample_next_token
                phase = "direct" if arm == "A" else "gold_execute"
                def engine_sample(logits, *args, **kwargs):
                    token = original(logits, *args, **kwargs)
                    record(phase, logits, token)
                    return token

                case = dict(arm=arm, question=question, budget=budget)
                if arm == "A":
                    prompt = tok.render_next_turn(question)
                    with patch.object(engine_module, "_sample_next_token", engine_sample):
                        case["actual"] = direct(engine, question, budget, 32)
                    case["prompts"] = {"direct": prompt}
                else:
                    sample = runtime.sample
                    decode = runtime._decode
                    prompts = {}

                    def resident_decode(phase_name, prompt, *args):
                        prompts[phase_name] = prompt.tolist()
                        return decode(phase_name, prompt, *args)

                    def resident_sample(logits, transitions, state):
                        phase_name = "understand" if int(state[2]) == 1 else "execute"
                        outcome = sample(logits, transitions, state)
                        record(phase_name, logits, outcome[0])
                        return outcome

                    u, us = runtime.frames["understand"]
                    e, es = runtime.frames["execute"]
                    with patch.object(runtime, "sample", resident_sample), patch.object(runtime, "_decode", resident_decode):
                        case["actual"] = runtime.generate(question, show_understanding=True,
                            max_understanding_tokens=budget, max_execution_tokens=budget)
                    generated = [row["selected"] for row in traces["understand"] if row["selected"] != eos]
                    gold = e + tok.encode("复制ABC") + es
                    with patch.object(engine_module, "_sample_next_token", engine_sample):
                        ids, reason = runtime._reference("execute", gold, budget, lambda: None, None)
                    case["gold_execution"] = {"ids": ids, "text": tok.decode(ids), "finish_reason": reason}
                    assert prompts["understand"] == u + tok.encode(question) + us
                    if traces["execute"]:
                        assert prompts["execute"] == e + generated + es
                    case["prompts"] = {**prompts, "gold_execute": gold}
                phase_outputs = {"direct": ("content", "execution_finish_reason"),
                                 "understand": ("understanding", "understanding_finish_reason"),
                                 "execute": ("content", "execution_finish_reason")}
                for phase_name, (field, reason) in phase_outputs.items():
                    rows = traces[phase_name]
                    if rows and case["actual"].get(reason) == "eos":
                        assert rows[-1]["selected"] == eos
                        assert b"".join(bytes.fromhex(row["bytes_hex"]) for row in rows[:-1]).decode("utf8") == case["actual"][field]
                case["rendered_prompts"] = {name: tok.decode(ids) for name, ids in case["prompts"].items()}
                case["traces"] = traces
                result["cases"].append(case)
    assert len({m["tokenizer_sha256"] for m in result["checkpoints"].values()}) == 1
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"token_trace.json")
    run(parser.parse_args().output)
