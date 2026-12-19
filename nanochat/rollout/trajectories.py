"""Retain action turns only after the whole episode passes verification."""

from . import transition, verify


def verified_episode(prompt, steps, respond, verifier, reference, env):
    messages = [{"role": "user", "content": prompt}]
    if verifier == "agent" and env.get("interactive"):
        state = env["initial"]
        for turn in range(env.get("max_steps", 64)):
            action = respond(list(messages), turn)
            if action.strip() not in env["transitions"].get(state, {}):
                return None
            state, observation = transition(env, state, action)
            messages.append({"role": "assistant", "content": action})
            if state == env["goal"]:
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
