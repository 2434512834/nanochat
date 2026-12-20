"""Exercise nanochat objectives with real Qwen logits, offline."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from scripts.qwen_quant_check import load
from scripts.chat_rl_rollout import tensorize_rollouts
from nanochat.stage_objectives import completion_logps, distillation_loss
from nanochat.training_routes.preference import preference_loss


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    prompt = tok.apply_chat_template([dict(role="user", content="中国首都是哪里？")],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = tok.encode(prompt)
    samples = []
    for reply in ("北京。", "不知道，可能是上海。"):
        ids = tok.encode(reply) + [tok.eos_token_id]
        samples.append(dict(generated_token_ids=ids, generated_count=len(ids), generated_sample_masks=[1]*len(ids),
                            last_token_id=ids[-1], terminal_token_id=ids[-1], finish_reason="eos"))
    _, x, y = tensorize_rollouts(prefix, samples, tok.pad_token_id, "cuda")
    lengths = (y != -1).sum(1)
    assert lengths.tolist() == [s["generated_count"] for s in samples]
    assert (y[:, :len(prefix)-1] == -1).all()
    y = y.masked_fill(y == -1, -100)
    with torch.no_grad():
        teacher = load("bf16")(x, use_cache=False).logits
        ref = completion_logps(teacher, y)
    results = {}
    for mode in ("bf16", "fp8"):
        m = load(mode)
        for kind in ("sft", "dpo", "ipo", "simpo", "kd"):
            m.zero_grad(set_to_none=True)
            logits = m(x, use_cache=False).logits
            scores = completion_logps(logits, y)
            if kind == "sft":
                loss = -scores[0]/lengths[0]
            elif kind == "kd":
                loss = distillation_loss(logits, teacher, y, 2., .5)
            else:
                loss, _ = preference_loss(kind, scores, ref, .1, lengths, .5)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
            assert torch.isfinite(loss) and norm > 0
            results[mode+"_"+kind] = [loss.item(), norm.item()]
            print(mode, kind, results[mode+"_"+kind])
        del m
    Path("outputs/downstream/objectives.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
