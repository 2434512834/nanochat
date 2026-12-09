"""Shared contracts for trainable, controllable reasoning traces.

Reasoning uses exact text delimiters. project thinking markers are atomic tokenizer
tokens, while local answer markers remain ordinary text owned by this layer.
"""

import math
import re
from dataclasses import dataclass
from itertools import groupby

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
STRUCTURED_REASONING_SECTIONS = ("[理解]", "[计划]", "[推理]", "[检查]")
_SECTION_PATTERN = re.compile("|".join(re.escape(section) for section in STRUCTURED_REASONING_SECTIONS))

REASONING_SYSTEM_PROMPT = (
    "Solve the problem carefully. Put private scratch work between <think> and </think>, "
    "then put only the concise final answer between <answer> and </answer>. "
    "Check the result before answering and do not place the final answer outside <answer>."
)
DIRECT_SYSTEM_PROMPT = (
    "Answer directly and concisely. Do not emit <think> or </think>. "
    "Put the final answer between <answer> and </answer>."
)

_STRUCTURED_REASONING_SUFFIX = (
    " Use exactly four labeled sections inside <think>: [理解] restate facts and the goal; "
    "[计划] list the steps or candidate approaches; [推理] carry out the derivation; "
    "[检查] test the result against the conditions, a counterexample, or an alternative. "
    "Do not claim a check that you did not perform."
)

_TRACE_RE = re.compile(
    r"^\s*<think>\s*(?P<thinking>.*?)\s*</think>\s*"
    r"<answer>\s*(?P<answer>.*?)\s*</answer>\s*$",
    re.DOTALL,
)
_ANSWER_ONLY_TRACE_RE = re.compile(
    r"^\s*<answer>\s*(?P<answer>.*?)\s*</answer>\s*$",
    re.DOTALL,
)
_ANSWER_RE = re.compile(r"<answer>\s*(?P<answer>.*?)\s*</answer>", re.DOTALL)
_DELIMITERS = (THINK_OPEN, THINK_CLOSE, ANSWER_OPEN, ANSWER_CLOSE)


@dataclass(frozen=True)
class ReasoningTrace:
    thinking: str
    answer: str
    valid: bool


def rollout_assistant_prefill_mode(reasoning_mode):
    return "thinking" if reasoning_mode else "direct"


def decode_rollout_completion(tokenizer, generated_tokens, *, reasoning_mode, terminal_token_ids):
    if generated_tokens and generated_tokens[-1] in terminal_token_ids:
        generated_tokens = generated_tokens[:-1]
    text = tokenizer.decode(generated_tokens)
    # Only the opening marker and its newline belong to the assistant prefill.
    return f"{THINK_OPEN}\n{text}" if reasoning_mode else text


def parse_reasoning_trace(text, *, require_thinking=True):
    if not isinstance(text, str):
        return ReasoningTrace("", "", False)
    match = _TRACE_RE.fullmatch(text)
    if match is None:
        if not require_thinking:
            answer_match = _ANSWER_ONLY_TRACE_RE.fullmatch(text)
            if answer_match is not None:
                answer = answer_match.group("answer").strip()
                valid = bool(answer) and not _contains_delimiter(answer)
                return ReasoningTrace("", answer, valid)
        return ReasoningTrace("", extract_final_answer(text), False)
    thinking = match.group("thinking").strip()
    answer = match.group("answer").strip()
    valid = (
        bool(answer)
        and (bool(thinking) or not require_thinking)
        and not _contains_delimiter(thinking)
        and not _contains_delimiter(answer)
    )
    return ReasoningTrace(thinking, answer, valid)


def extract_final_answer(text):
    """Return the tagged final answer, falling back to the original completion."""
    if not isinstance(text, str):
        return ""
    matches = list(_ANSWER_RE.finditer(text))
    # Generation can accidentally emit an early draft answer and then revise
    # it. Prefer the final tagged answer rather than scoring the draft.
    return (matches[-1].group("answer") if matches else text).strip()


def has_structured_reasoning(text):
    labels = _SECTION_PATTERN.findall(text)
    return tuple(label for label, _ in groupby(labels)) == STRUCTURED_REASONING_SECTIONS


def _reasoning_cost_chars(completion, trace):
    """Measure scratch cost even when the trace deliberately breaks format."""
    if trace.valid:
        return len(trace.thinking)
    if not isinstance(completion, str):
        return 0
    # A malformed completion has no trustworthy scratch/answer boundary. Count
    # the entire emission so stray tags cannot hide an arbitrarily long prefix
    # from the overlong-reasoning penalty.
    return len(completion.strip())


def reasoning_reward(
    completion,
    *,
    correct,
    format_bonus=0.1,
    max_thinking_chars=0,
    overlong_penalty=0.0,
    structure_bonus=0.0,
    verification_bonus=0.0,
    process_score=0.0,
    process_bonus=0.0,
    reward_aux_on_incorrect=False,
    process_reward_on_incorrect=False,
):
    """Reward answer correctness, format, and optional auditable structure.

    Structure bonuses are deliberately separate from correctness: labels can
    be faked, so only an external task verifier can establish whether the
    reasoning is actually valid.
    """
    bonus_values = {
        "format_bonus": format_bonus,
        "overlong_penalty": overlong_penalty,
        "structure_bonus": structure_bonus,
        "verification_bonus": verification_bonus,
        "process_bonus": process_bonus,
    }
    for name, value in bonus_values.items():
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if float(structure_bonus) != 0.0 or float(verification_bonus) != 0.0:
        raise ValueError(
            "structure_bonus and verification_bonus are disabled: presentation "
            "labels are not process evidence; use an external process_score"
        )
    if isinstance(max_thinking_chars, bool) or not isinstance(max_thinking_chars, int):
        raise TypeError("max_thinking_chars must be an integer")
    if max_thinking_chars < 0:
        raise ValueError("max_thinking_chars must be non-negative")
    if not isinstance(reward_aux_on_incorrect, bool):
        raise TypeError("reward_aux_on_incorrect must be a bool")
    if not isinstance(process_reward_on_incorrect, bool):
        raise TypeError("process_reward_on_incorrect must be a bool")

    trace = parse_reasoning_trace(completion)
    reward = float(bool(correct))
    # Do not pay for a polished but incorrect chain by default. This keeps
    # format/phase labels from becoming a reward-hacking target. A caller may
    # explicitly opt in during a format-only warm-up run.
    process_score = float(process_score)
    process_bonus = float(process_bonus)
    if not 0.0 <= process_score <= 1.0:
        raise ValueError("process_score must be in [0, 1]")
    # Format is still outcome-gated: a malformed or fabricated trace should
    # never earn a presentation bonus. Dense process supervision is different:
    # a response may have several verified correct steps and a wrong final
    # answer, so those process checks remain useful learning signal.
    format_auxiliary_eligible = bool(correct) or reward_aux_on_incorrect
    process_auxiliary_eligible = (
        bool(correct) or reward_aux_on_incorrect or process_reward_on_incorrect
    )
    # External process evidence is independent of the presentation format. A
    # correct answer with a malformed/missing tag should lose format bonuses,
    # but it must not silently lose a separately verified process reward.
    if process_auxiliary_eligible:
        reward += process_bonus * process_score
    if trace.valid and format_auxiliary_eligible:
        reward += float(format_bonus)
    reasoning_cost_chars = _reasoning_cost_chars(completion, trace)
    if max_thinking_chars > 0 and reasoning_cost_chars > max_thinking_chars:
        overflow = (reasoning_cost_chars - max_thinking_chars) / max_thinking_chars
        reward -= float(overlong_penalty) * min(1.0, overflow)
    return reward


def reasoning_instruction(mode="on", *, structured=True):
    if mode not in {"on", "off"}:
        raise ValueError("reasoning mode must be 'on' or 'off'")
    if not isinstance(structured, bool):
        raise TypeError("structured must be a bool")
    prompt = REASONING_SYSTEM_PROMPT if mode == "on" else DIRECT_SYSTEM_PROMPT
    if mode == "on" and structured:
        prompt += _STRUCTURED_REASONING_SUFFIX
    return prompt


def with_reasoning_instruction(conversation, *, mode="on", process_steps=False, structured=None):
    if not isinstance(conversation, dict) or not isinstance(conversation.get("messages"), list):
        raise ValueError("conversation must contain a messages list")
    messages = [dict(message) for message in conversation["messages"]]
    if process_steps and mode != "on":
        raise ValueError("process steps require reasoning mode")
    if structured is None:
        structured = not process_steps
    reasoning_text = reasoning_instruction(mode, structured=structured)
    if process_steps:
        reasoning_text += (
            " Inside <think>, put each logical step within its own <step>...</step>"
            " block. A step may span multiple lines. Put all reasoning text inside these blocks."
        )
        if structured:
            reasoning_text += " Place each section label inside its step block. Keep the four sections in order."
    if messages and messages[0].get("role") == "system":
        original = messages[0].get("content", "")
        if not isinstance(original, str):
            raise ValueError("system message content must be a string")
        # Preserve application/developer constraints instead of silently
        # replacing them with the reasoning prompt.
        messages[0] = {
            **messages[0],
            "content": f"{original.rstrip()}\n\n{reasoning_text}"
            if original.strip()
            else reasoning_text,
        }
    else:
        messages.insert(0, {"role": "system", "content": reasoning_text})
    return {**conversation, "messages": messages}


def _contains_delimiter(value):
    return any(delimiter in value for delimiter in _DELIMITERS)
