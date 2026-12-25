"""Retain action turns only after the whole episode passes verification."""

from .session import Session
from nanochat.rollout import verify


def verified_episode(prompt, steps, respond, verifier, reference, env):
    messages = [{"role": "user", "content": prompt}]
    if verifier == "agent" and env.get("interactive"):
        episode = Session(env)
        for turn in range(env.get("max_steps", 64)):
            action = respond(list(messages), turn)
            if not isinstance(action, str) or not action.strip():
                return None
            if episode.workspace is None and action.strip() not in env["transitions"].get(episode.state, {}):
                return None
            observation = episode.step(action)
            messages.append({"role": "assistant", "content": action})
            if episode.done:
                if not episode.passed:
                    return None
                if env.get("protocol_version") == 2:
                    # Keep incorrect decisions visible for recovery. Do not change the
                    # history seen by the responder (it may bind exact token prefixes).
                    for message, event in zip(messages[1::2], episode.events, strict=True):
                        if not event["valid_format"] or event["error_type"] in {
                            "INVALID_ARGUMENT", "DUPLICATE_CALL", "UNKNOWN_TOOL", "TYPE_ERROR",
                            "MISSING_ARGUMENT", "INVALID_JSON",
                        }:
                            message["train"] = False
                return messages
            messages.append({"role": "user", "content": observation})
        return None
    for turn, step in enumerate(steps):
        action = respond(list(messages), turn)
        if action.strip() != step["action"].strip():
            return None
        messages.extend(
            [{"role": "assistant", "content": action}, {"role": "user", "content": step["observation"]}]
        )
    answer = respond(list(messages), len(steps))
    if not verify(verifier, reference, answer, messages, env):
        return None
    return [*messages, {"role": "assistant", "content": answer}]
