"""On-policy sampling with task-specific verification and scripted observations."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import random
import time
from collections import deque

import torch

from nanochat.rewards import score, suspicious, validate
from nanochat.agent.session import Session, transition, validate_interactive


class InvalidReward(ValueError):
    """Signal a score outside its contract before clipping or normalization."""


def specification(row, default, gold):
    verifier = row.get("verifier", default) if default == "mixed" else default
    history = row.get("messages", [{"role":"user", "content":row.get("prompt","")}, {}])[:-1]
    env = row.get("environment", {})
    output_mode = row.get("output_mode", "chat")
    from nanochat.reasoning.protocol import ANSWER_MODES
    if output_mode not in ANSWER_MODES:
        raise ValueError(f"Unsupported RLVR output mode: {output_mode!r}")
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
        if output_mode != "chat":
            raise ValueError("Interactive agent tasks require chat output mode")
        validate_interactive(verifier, steps, env)
    if output_mode != "chat":
        env = {**env, "_output_mode": output_mode}
    return verifier, steps, history, env, difficulty


def verify(verifier, gold, text, history=(), env=None):
    return score(verifier, history, text, gold, env or {}) == 1


def _scored_completion(text, verifier, env):
    """Validate visible format before handing the answer to a task verifier."""
    mode = env.get("_output_mode", "chat")
    if mode == "chat":
        return text
    from nanochat.reasoning.protocol import parse_completion
    parsed = parse_completion(text, mode)
    if not parsed.format_valid:
        return None
    if mode == "steps" and verifier in ("process", "algebra_process"):
        return "\n".join((parsed.reasoning_content, parsed.content))
    return parsed.content


def prompt(example):
    ids, labels = example[0]
    start = next(i for i, t in enumerate(labels) if t != -100) + 1
    return tuple(ids[:start])


class _ReservedSeeds:
    """Read-only reservation boundary for one stream-v2 sampler."""

    def __init__(self, cursor, size):
        self.remaining = deque(cursor.randrange(2**31) for _ in range(size))

    def randrange(self, stop):
        if stop != 2**31 or not self.remaining:
            raise ValueError("Rollout sampler exceeded its seed reservation")
        return self.remaining.popleft()


def stream_groups(examples, sample, rng, prefetch, *, group_size=None, legacy_rng=False):
    """Bound in-flight groups and consume in submission order before optimizer.step."""
    if group_size is not None and (type(group_size) is not int or group_size < 1):
        raise ValueError("Expected positive rollout group size")
    if not prefetch or not examples:
        for example in examples:
            yield sample(example, rng)
        return
    if not legacy_rng and group_size is None:
        raise ValueError("Prefetch requires the exact rollout group_size")
    # Never publish RNG advances for unconsumed work on close or failure.
    cursor = random.Random(0)
    cursor.setstate(rng.getstate())
    pending = deque()

    def consume():
        future, state, worker = pending.popleft()
        value = future.result()
        if not legacy_rng and worker.remaining:
            raise ValueError("Rollout sampler left unused seeds")
        rng.setstate(state)
        return value

    with ThreadPoolExecutor(max_workers=min(prefetch, len(examples))) as pool:
        for example in examples:
            if legacy_rng:
                # Compatibility with checkpoints written before stream v2.
                worker = random.Random(cursor.getrandbits(64))
            else:
                # sample_group consumes exactly one randrange per candidate.
                # Reserve that same contiguous slice on the producer thread.
                worker = _ReservedSeeds(cursor, group_size)
            pending.append((pool.submit(sample, example, worker), cursor.getstate(), worker))
            if len(pending) == prefetch:
                yield consume()
        while pending:
            yield consume()


def sample_group(model, tok, example, rng, limit, args, scorer, evaluate, tasks, *,
                 audit=False, evidence=None, include_raw=False):
    from nanochat.training_routes.agent_examples import task_key
    key = prompt(example)
    identity = task_key(example)
    verifier, steps, history_messages, env, _ = tasks[identity] if tasks is not None else (args.verifier, [], [], {}, 0)
    answer = tok.decode(list(example[0][1][len(key)-1:-1]))
    stop = tok.encode_special("<|assistant_end|>")
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}

    @torch.no_grad()
    def episode(seed):
        lengths = []
        actions = set()
        replies = []
        seconds = dict(generation=0., tools=0., verification=0.)

        def finish(seq, raw, issue="", learned=0.):
            # Check before multiplying. Tiny negatives can round to -0.0,
            # and converting a huge integer to float can raise on only one rank.
            if (type(raw) not in (int, float) or not 0 <= raw <= 1
                    or type(learned) not in (int, float) or not 0 <= learned <= 1):
                raise InvalidReward("Invalid verifier or learned reward")
            bonus = .25 * learned
            if evidence is not None:
                events = getattr(session, "events", [])
                errors = [event["error_type"] for event in events if event.get("error_type")]
                if issue:
                    errors.append(issue)
                diagnostics = session.diagnostics() if interactive and env.get("protocol_version") == 2 else {}
                evidence.episode(dict(identity=identity, seed=seed, length=sum(lengths), turns=lengths,
                                      replies=replies, events=events, errors=errors, diagnostics=diagnostics,
                                      seconds=seconds, verified=raw == 1, raw_reward=raw, learned_bonus=bonus))
            if audit:
                return seq, raw, tuple(lengths), issue, bonus
            # In strict mode only independently verified successes may
            # receive a learned bonus. Joint control consumes raw components.
            if not bonus or (getattr(args, "verified_bonus_only", False) and raw != 1):
                shaped = raw
            else:
                shaped = raw + bonus if raw == 1 else min(.999, raw + bonus)
            return (seq, shaped, raw) if include_raw else (seq, shaped)

        prefix = list(key)
        labels = [-100] * (len(prefix)-1)
        interactive = verifier == "agent" and env.get("interactive")
        turns = env.get("max_steps", 64) if interactive else len(steps)+1
        session = Session(env) if interactive else None
        remaining = getattr(args, "episode_budget", 0) or limit
        if interactive and getattr(example, "info", {}).get("token_budget"):
            remaining = min(remaining, example.info["token_budget"])
        for turn in range(turns):
            reply = []
            if evidence is not None:
                started = time.monotonic()
            for token in model.generate(prefix, min(remaining, args.reply_budget, limit-len(prefix)),
                                        temperature=0. if evaluate else getattr(args, "temperature", 1.),
                                        seed=(seed+turn) % 2**31):
                reply.append(token)
                if token in special:
                    break
            if not reply:
                raise ValueError("Empty rollout")
            if evidence is not None:
                seconds["generation"] += time.monotonic() - started
                replies.append(dict(ids=reply, text=tok.decode(reply), stopped=reply[-1] == stop))
            remaining -= len(reply)
            lengths.append(len(reply))
            labels.extend(reply)
            seq = (prefix + reply[:-1], labels)
            text = tok.decode(reply[:-1]).strip() if reply[-1] == stop else ""
            repeat = getattr(args, "max_repeat", 0) or (3 if audit or getattr(args, "joint_policy", False) else 0)
            issue = "invalid" if not text or "\ufffd" in text else "suspicious" if suspicious(text, repeat) else ""
            valid = not issue
            if interactive:
                if not valid:
                    return finish(seq, 0., issue)
                if session.workspace is None:
                    if (audit or getattr(args, "joint_policy", False)) and (session.state, text) in actions:
                        return finish(seq, 0., "loop")
                    actions.add((session.state, text))
                if evidence is not None:
                    started = time.monotonic()
                observation = session.step(text)
                if evidence is not None:
                    seconds["verification" if session.done else "tools"] += time.monotonic() - started
                if session.done:
                    reward = float(session.passed)
                    learned = 0.
                    if env.get("protocol_version") == 2 and not evaluate:
                        reward = session.reward(getattr(args, "agent_reward_config", None))
                        # Never give a learned bonus to an unverified trajectory.
                        if session.passed and scorer:
                            learned = scorer(prefix, text)
                    return finish(seq, reward, learned=learned)
            elif turn == len(steps):
                scored = _scored_completion(text, verifier, env) if valid else None
                if valid and scored is None:
                    issue = "format"
                reward = score(verifier, history_messages, scored, answer, env) if scored is not None else 0.
                learned = scorer(prefix, text) if scorer and scored is not None else 0.
                return finish(seq, reward, issue, learned)
            elif not valid or text != steps[turn]["action"].strip():
                return finish(seq, 0., issue)
            # Terminal actions above can succeed on the last allowed token.
            # For unfinished episodes, stop before extending the labels shared
            # with seq. No observation will be consumed without another turn.
            if remaining <= 0:
                return finish(seq, 0., "budget")
            history = prefix + reply
            prefix = tok.render_next_turn(observation if interactive else steps[turn]["observation"],
                                          history_tokens=history)
            if interactive and len(prefix) >= limit:
                return finish(seq, 0., "context")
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
