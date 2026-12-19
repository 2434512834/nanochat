"""On-policy sampling with task-specific verification and scripted observations."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import random
from collections import deque

import torch

from nanochat.rewards import score, suspicious, validate


def specification(row, default, gold):
    verifier = row.get("verifier", default) if default == "mixed" else default
    history = row.get("messages", [{"role":"user", "content":row.get("prompt","")}, {}])[:-1]
    env = row.get("environment", {})
    validate(verifier, history, gold, env)
    if verifier == "numeric_last":
        try:
            if not Decimal(gold).is_finite():
                raise ValueError("Expected finite numeric gold")
        except InvalidOperation as exc:
            raise ValueError("Invalid numeric gold") from exc
    difficulty = row.get("difficulty", 0)
    if type(difficulty) not in (int,float) or not 0 <= difficulty <= 1:
        raise ValueError("difficulty must be in [0,1]")
    steps = row.get("agent_steps", [])
    if not isinstance(steps, list) or any(not isinstance(s, dict) or not all(
            isinstance(s.get(k), str) and s[k].strip() for k in ("action", "observation")) for s in steps):
        raise ValueError("agent_steps must contain action and observation strings")
    if env.get("interactive"):
        if verifier != "agent" or steps or env["initial"] == env["goal"]:
            raise ValueError("Interactive agent requires a distinct goal and no scripted steps")
        if type(env.get("max_steps", 64)) is not int or not 1 <= env.get("max_steps", 64) <= 256:
            raise ValueError("Invalid interactive step budget")
        observations = env.get("observations", {})
        if (not isinstance(observations, dict) or
                not all(isinstance(s, str) and s.strip() for s in observations.values()) or
                not isinstance(env["goal"], str) or not env["goal"].strip()):
            raise ValueError("Expected a string goal and nonempty text observations")
        for state, actions in env["transitions"].items():
            if not isinstance(actions, dict) or not all(isinstance(a, str) and a.strip() and
                    isinstance(dest, str) and dest.strip() for a, dest in actions.items()):
                raise ValueError("Expected string actions and destination states")
    return verifier, steps, history, env, difficulty


def transition(env, state, action):
    dest = env["transitions"].get(state, {}).get(action.strip())
    new_state = state if dest is None else dest
    observation = env.get("observations", {}).get(new_state, new_state)
    return new_state, observation if dest is not None else "Invalid action. " + observation


def verify(verifier, gold, text, history=(), env=None):
    return score(verifier, history, text, gold, env or {}) == 1


def prompt(example):
    ids, labels = example[0]
    start = next(i for i, t in enumerate(labels) if t != -100) + 1
    return tuple(ids[:start])


def stream_groups(examples, sample, rng, prefetch):
    """Bound in-flight groups and consume in submission order before optimizer.step."""
    if not prefetch:
        for example in examples:
            yield sample(example, rng)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=min(prefetch, len(examples))) as pool:
        for example in examples:
            pending.append(pool.submit(sample, example, random.Random(rng.getrandbits(64))))
            if len(pending) == prefetch:
                result = pending.popleft().result()
                yield result
        while pending:
            yield pending.popleft().result()


def sample_group(model, tok, example, rng, limit, args, scorer, evaluate, tasks):
    key = prompt(example)
    verifier, steps, history_messages, env, _ = tasks[key] if tasks is not None else (args.verifier, [], [], {}, 0)
    answer = tok.decode(list(example[0][1][len(key)-1:-1]))
    stop = tok.encode_special("<|assistant_end|>")
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}

    @torch.no_grad()
    def episode(seed):
        prefix = list(key)
        labels = [-100] * (len(prefix)-1)
        interactive = verifier == "agent" and env.get("interactive")
        turns = env.get("max_steps", 64) if interactive else len(steps)+1
        state = env.get("initial")
        for turn in range(turns):
            reply = []
            for token in model.generate(prefix, min(args.reply_budget, limit-len(prefix)),
                                        temperature=0. if evaluate else 1., seed=(seed+turn) % 2**31):
                reply.append(token)
                if token in special:
                    break
            if not reply:
                raise ValueError("Empty rollout")
            labels.extend(reply)
            seq = (prefix + reply[:-1], labels)
            text = tok.decode(reply[:-1]).strip() if reply[-1] == stop else ""
            valid = bool(text) and "\ufffd" not in text and not suspicious(text, getattr(args, "max_repeat", 0))
            if interactive:
                if not valid:
                    return seq, 0.
                state, observation = transition(env, state, text)
                if state == env["goal"] or turn == turns-1:
                    return seq, float(state == env["goal"])
            elif turn == len(steps):
                reward = score(verifier, history_messages, text, answer, env) if valid else 0.
                if scorer and valid:
                    bonus = .25 * scorer(prefix, text)
                    reward = reward + bonus if reward == 1 else min(.999, reward + bonus)
                return seq, reward
            elif not valid or text != steps[turn]["action"].strip():
                return seq, 0.
            history = prefix + reply
            prefix = tok.render_next_turn(observation if interactive else steps[turn]["observation"],
                                          history_tokens=history)
            if interactive and len(prefix) >= limit:
                return seq, 0.
            if len(prefix) >= limit:
                raise ValueError("Agent trajectory exceeds context budget")
            labels.extend([-100] * (len(prefix) - len(history)))

    if evaluate:
        return [episode(0)]
    seeds = [rng.randrange(2**31) for _ in range(args.group_size)]
    workers = min(getattr(args, "rollout_workers", 1), len(seeds))
    if workers == 1:
        return list(map(episode, seeds))
    # Dispatch asynchronously, then restore seed order before updating this policy.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(episode, seeds))
