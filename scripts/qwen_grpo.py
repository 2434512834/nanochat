"""Resumable Qwen GRPO on Chinese arithmetic, one sampling group across ranks."""
import argparse
import json
from pathlib import Path

import torch
from nanochat.qwen_runtime import distributed, load_qwen_tokenizer, training_state
from nanochat.training_routes.advantages import group_advantages
from nanochat.training_routes.policy import clipped
from scripts.chat_rl_rollout import tensorize_rollouts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--resume", type=Path)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--samples-per-rank", type=int, default=8)
    p.add_argument("--max-attempts", type=int, help="Hard sampling limit for this invocation, including skipped groups")
    args = p.parse_args()
    if min(args.steps, args.samples_per_rank) < 1 or args.save_every < 0:
        p.error("Invalid steps or sample count")
    if args.max_attempts is not None and args.max_attempts < 1:
        p.error("--max-attempts must be positive")
    with distributed("cuda") as workers:
        if args.samples_per_rank * workers.size < 2:
            p.error("At least two global samples are required")
        train(args, workers)


def attempt_limits(remaining, max_attempts):
    if max_attempts is not None:
        return max_attempts, max_attempts
    # Allow short restarts to cross long runs of equal rewards.
    initial = max(128, 12 * remaining)
    return initial, initial * 2


def save_progress(workers, output, model, tok, opt, settings, step, next_attempt, last_save):
    if last_save != (step, next_attempt):
        if last_save and last_save[0] == step:
            # Skipped groups consumed RNG after the scheduled checkpoint.
            output = output / "recovery"
            output.mkdir(exist_ok=True)
        workers.save(output, model, tok, opt, step=step, next_attempt=next_attempt, **settings)
    return output / f"step-{step}"


def train(args, workers):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, GenerationConfig
    if args.resume:
        state = training_state(args.resume)
    if not workers.rank:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    tok = load_qwen_tokenizer(args.resume or args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).cuda()
    if args.resume:
        model = PeftModel.from_pretrained(base, args.resume, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                               target_modules=["q_proj","v_proj"]))
    model.eval()
    wrapped = workers.wrap(model)
    if workers.rank:
        torch.manual_seed(42 + workers.rank)
    params = [w for w in model.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    cfg = GenerationConfig(do_sample=True, top_k=0, top_p=1., temperature=1.,
                           num_return_sequences=args.samples_per_rank, max_new_tokens=8, eos_token_id=tok.eos_token_id,
                           pad_token_id=tok.pad_token_id)
    step = first_attempt = 0
    settings = dict(model=args.model, mode="grpo", samples_per_rank=args.samples_per_rank,
                    reward_version=1, policy_epochs=2, temperature=1.3)
    if args.resume:
        if any(state.get(k) != v for k,v in settings.items()):
            raise ValueError("GRPO settings or base model changed")
        step, first_attempt = state["step"], state["next_attempt"]
        if step >= args.steps:
            raise ValueError("--steps must exceed the completed step")
        workers.restore(state, opt)
        del state
    start_step = step
    initial, limit = attempt_limits(args.steps - step, args.max_attempts)
    last_save = None
    for used in range(limit):
        if used == initial:
            if step == start_step:
                break
            if not workers.rank:
                print(f"Extending sampling budget from {initial} to {limit} groups", flush=True)
        attempt = first_attempt + used
        a, b = 13+attempt, 7+attempt%5
        prompt = tok.apply_chat_template([dict(role="user", content=f"{a}乘以{b}等于多少？只输出阿拉伯数字。")],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        x = tok(prompt + f"{a} × {b} = ", return_tensors="pt").to("cuda")
        prefix = x.input_ids[0].tolist()
        sampled = model.generate(**x, generation_config=cfg, top_p=1., temperature=1.3,
                                 top_k=0)[:,len(prefix):].tolist()
        rewards, records, answers = [], [], []
        for ids in sampled:
            end = tok.eos_token_id in ids
            if end:
                ids = ids[:ids.index(tok.eos_token_id)+1]
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            answers.append(answer)
            rewards.append(float(end and answer.rstrip("。.") == str(a*b)))
            records.append(dict(generated_token_ids=ids, generated_count=len(ids), generated_sample_masks=[1]*len(ids),
                                last_token_id=ids[-1], terminal_token_id=ids[-1] if end else None,
                                finish_reason="eos" if end else "length"))
        samples = workers.gather((answers, rewards))
        rewards = [r for _, group in samples for r in group]
        next_attempt = attempt + 1
        valid = min(rewards) != max(rewards)
        skipped = next_attempt - step - int(valid)
        if not workers.rank and next_attempt % 100 == 0:
            print(f"groups={next_attempt} skipped={skipped} skip_rate={skipped/next_attempt:.2%}", flush=True)
        if not valid:
            continue
        _, inputs, targets = tensorize_rollouts(prefix, records, tok.pad_token_id, "cuda")
        advantage = group_advantages(torch.tensor(rewards, device="cuda"), "grpo").chunk(workers.size)[workers.rank]
        mask = targets != -1
        def logps(policy):
            logits = policy(inputs, use_cache=False).logits
            return -torch.nn.functional.cross_entropy(logits.float().transpose(1,2)/1.3, targets,
                                                       ignore_index=-1, reduction="none")
        with torch.no_grad():
            old = logps(model)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            terms = clipped(logps(wrapped), old, advantage[:,None], .2, .2)
            loss = ((terms*mask).sum(1)/mask.sum(1)).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            loss = workers.mean(loss)
            if not norm.item() or not torch.isfinite(loss):
                raise RuntimeError("Invalid policy update")
            opt.step()
        step += 1
        answers = [v for group, _ in samples for v in group]
        row = dict(step=step, attempt=attempt, answer=a*b, samples=answers, rewards=rewards,
                   skipped_groups=skipped, skip_rate=skipped/next_attempt,
                   loss=loss.item(), norm=norm.item())
        if not workers.rank:
            print(row, flush=True)
            with (args.output/"rollout.jsonl").open("a") as f:
                print(json.dumps(row, ensure_ascii=False), file=f)
        if step == args.steps or (args.save_every and step % args.save_every == 0):
            workers.save(args.output, model, tok, opt, step=step, next_attempt=next_attempt, **settings)
            last_save = (step, next_attempt)
        if step == args.steps:
            return
    path = save_progress(workers, args.output, model, tok, opt, settings, step, next_attempt, last_save)
    raise RuntimeError(
        f"Sampling budget exhausted at step {step}/{args.steps} after {next_attempt-first_attempt} groups "
        f"({skipped}/{next_attempt} skipped overall). Resume with --resume {path} "
        "and a new --output directory."
    )


if __name__ == "__main__":
    main()
