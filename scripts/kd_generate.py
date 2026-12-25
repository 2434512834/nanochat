"""Generate offline sequence-KD targets with a local nanochat or Qwen teacher."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.encoding import hf_completion_prefix
from scripts.post_train import field, read_rows


class InvalidAnswer(ValueError):
    """Generation failed the complete plain-text answer contract."""


def _hf_tokens(model, tok, prefix, budget, temperature, seed):
    device = model.device
    x = torch.tensor([prefix], device=device, dtype=torch.long)
    sampling = temperature > 0
    # HF sampling uses the default generator. Restore the caller's RNG even
    # when a rejected sample or generation error interrupts the rollout.
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices, enabled=sampling):
        if sampling:
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
        output = model.generate(
            x, attention_mask=torch.ones_like(x), max_new_tokens=budget,
            do_sample=sampling, temperature=temperature if sampling else None,
            top_p=1.0 if sampling else None, top_k=0 if sampling else None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            return_dict_in_generate=False,
        )
    return output[0, len(prefix):].tolist()


@torch.no_grad()
def generate(model, tok, prompt, limit, *, temperature=0, seed=42, token_counter=None):
    history = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    native = hasattr(tok, "render_for_completion")
    if native:
        prefix = tok.render_for_completion({"messages": [*history, {"role": "assistant", "content": ""}]})
        stop = tok.encode_special("<|assistant_end|>")
        special = {tok.encode_special(name) for name in tok.get_special_tokens()}
        policy = getattr(model, "context_policy", None)
        context = policy.runtime_max_len if policy else model.config.sequence_len
    else:
        prefix = hf_completion_prefix(tok, history)
        stop = tok.eos_token_id
        if stop is None:
            raise ValueError("Teacher tokenizer requires an EOS token")
        special = set(tok.all_special_ids)
        context = model.config.max_position_embeddings
    tokens = []
    budget = min(limit, context - len(prefix))
    if budget < 2:
        raise InvalidAnswer("Prompt leaves no room for teacher answer")
    generated = (model.generate(prefix, budget, temperature=temperature, seed=seed) if native
                 else _hf_tokens(model, tok, prefix, budget, temperature, seed))
    # HF has already computed the whole sequence even if validation stops early.
    if not native and token_counter is not None:
        token_counter["generated"] += len(generated)
    for token in generated:
        if native and token_counter is not None:
            token_counter["generated"] += 1
        if token == stop:
            answer = tok.decode(tokens)
            if answer.strip() and "\ufffd" not in answer:
                return answer
            break
        if token in special:
            break
        tokens.append(token)
    raise InvalidAnswer("Invalid, empty or unfinished teacher answer")


def main(*, rejection_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reject-samples", type=int, default=0,
                        help="Try up to N stochastic teacher completions, keep the first verified one")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if rejection_only and args.reject_samples < 1:
        parser.error("Rejection sampling requires --reject-samples >= 1")
    if args.reject_samples < 0:
        parser.error("--reject-samples must be nonnegative")
    model, tok, meta = build_model(args.source, args.source_step, torch.device(args.device), "eval")
    teacher = meta.get("checkpoint_id")
    if not teacher and meta.get("architecture") == "qwen":
        # Unmodified HF snapshots have no nanochat training manifest.
        source = Path(args.source).resolve()
        if source.parent.name == "snapshots":
            teacher = f"qwen:{source.parent.parent.name}/{source.name}@{args.source_step}"
        else:
            teacher = f"qwen:{source}@{args.source_step}"
    if not teacher:
        raise ValueError("Missing teacher checkpoint identity")
    lines = []
    for index, row in enumerate(read_rows(args.prompts, {})):
        if "agent_metadata" in row or (isinstance(row.get("environment"), dict)
                                      and row["environment"].get("protocol_version") == 2):
            raise ValueError("For v2 agent tasks use scripts.agent_data distill to bind splits, "
                             "tool observations and recovery masks to the source manifest")
        prompt = field(row, "prompt")
        if args.reject_samples:
            from nanochat.rollout import specification, verify
            gold = field(row, "answer")
            verifier, steps, history, env, _ = specification(row, "mixed", gold)
            if steps or env.get("interactive"):
                from nanochat.agent.trajectories import verified_episode
                for attempt in range(args.reject_samples):
                    seed = args.seed + index * args.reject_samples + attempt
                    def respond(messages, turn, seed=seed):
                        return generate(model, tok, messages, args.max_tokens, temperature=1.,
                                        seed=(seed + turn * 1000003) % 2**31)
                    try:
                        trajectory = verified_episode(prompt, steps, respond, verifier, gold, env)
                    except InvalidAnswer:
                        continue
                    if trajectory is not None:
                        lines.append(json.dumps(dict(messages=trajectory, teacher=teacher,
                                                     seed=seed, verifier=verifier), ensure_ascii=False))
                        break
                continue
            for attempt in range(args.reject_samples):
                try:
                    answer = generate(model, tok, prompt, args.max_tokens, temperature=1.,
                                      seed=args.seed + index * args.reject_samples + attempt)
                except InvalidAnswer:
                    continue
                if verify(verifier, gold, answer, history, env):
                    break
            else:
                continue
        else:
            answer = generate(model, tok, prompt, args.max_tokens)
        lines.append(json.dumps(dict(prompt=prompt, response=answer, teacher=teacher),
                                ensure_ascii=False))
    if not lines:
        raise ValueError("No teacher responses passed verification")
    with Path(args.output).open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
