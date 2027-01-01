"""Canonical reasoning regions, visible headings, and response parsing."""

from dataclasses import dataclass


REGION_SCHEMA_VERSION = 1
CHAT_REGION_NAMES = ("ignore", "general", "plan", "reasoning", "verification", "answer", "format", "end", "tool_call")
# Tool envelope regions are additive. Legacy IDs and the ordinary chat contract stay stable.
REGION_NAMES = (*CHAT_REGION_NAMES, "preamble", "tool_argument")
REGION_IDS = {name: index for index, name in enumerate(REGION_NAMES)}
ANSWER_MODES = ("chat", "direct", "steps")
HEADINGS = {"plan": "【拆解】", "reasoning": "【推导】", "verification": "【校验】", "final": "【答案】"}
_HEADING_PARTS = {heading: part for part, heading in HEADINGS.items()}
_PART_SEQUENCE = tuple(HEADINGS)
MODE_INSTRUCTIONS = {
    "direct": "请只给最终答案，不要输出推导或标题。",
    "steps": "请分步求解，逐行输出可验证的步骤，最后在【答案】段给出答案。",
}


def _check_mode(mode):
    if mode not in ANSWER_MODES:
        raise ValueError(f"Answer mode must be one of {ANSWER_MODES}, got {mode!r}")


def condition_prompt(prompt, mode):
    """Add the same visible output instruction in training and user chat."""
    _check_mode(mode)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The user question must be nonempty text")
    return prompt if mode == "chat" else f"{prompt}\n\n{MODE_INSTRUCTIONS[mode]}"


def _valid_section_order(parts):
    return (len(parts) == len(set(parts)) and "reasoning" in parts and "final" in parts
            and tuple(parts) == tuple(part for part in _PART_SEQUENCE if part in parts))


def structured_answer_mode(parts, mode=None):
    """Validate structured assistant parts and infer direct versus stepwise output."""
    sections = [part for part in parts if part in HEADINGS]
    if not sections:
        if mode is not None and mode != "chat":
            raise ValueError("A step or direct message requires structured answer parts")
        return "chat"
    if "text" in parts:
        raise ValueError("Use typed sections throughout a structured answer")
    inferred = "direct" if sections == ["final"] else "steps"
    if mode is not None and mode != inferred:
        raise ValueError("Assistant parts do not match their answer mode")
    if inferred == "steps" and not _valid_section_order(sections):
        raise ValueError("Structured steps require ordered, unique reasoning and final sections")
    if parts[-1] != "final":
        raise ValueError("The final answer must be the last assistant part")
    return inferred


def normalize_part_text(text):
    """Keep structured bodies nonempty and reserve section headings for the renderer."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("A structured assistant section cannot be empty")
    if any(_reserved_title_line(line) for line in text.split("\n")):
        raise ValueError("A structured assistant section cannot contain an unescaped heading")
    return text


def _reserved_title_line(line):
    return any(line.lstrip().startswith(heading) for heading in _HEADING_PARTS)


@dataclass(frozen=True)
class ParsedCompletion:
    content: str
    reasoning_content: str | None = None
    verification_content: str | None = None
    plan_content: str | None = None
    format_valid: bool = True
    reason_code: str | None = None
    step_count: int = 0


def parse_completion(text, mode, *, max_steps=None):
    """Parse a complete visible response with optional post-generation step acceptance."""
    _check_mode(mode)
    if not isinstance(text, str):
        raise ValueError("The visible response must be text")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ParsedCompletion("", format_valid=False, reason_code="empty_response")
    if mode == "chat":
        return ParsedCompletion(text)
    if mode == "direct":
        if any(_reserved_title_line(line) for line in text.split("\n")):
            return ParsedCompletion("", format_valid=False, reason_code="unexpected_heading")
        return ParsedCompletion(text)

    sections = {}
    current = None
    for line in text.split("\n"):
        title = line.strip()
        if title in _HEADING_PARTS:
            current = _HEADING_PARTS[title]
            if current in sections:
                return ParsedCompletion("", format_valid=False, reason_code="duplicate_section")
            sections[current] = []
        elif _reserved_title_line(line) or (current is None and title):
            return ParsedCompletion("", format_valid=False, reason_code="malformed_heading")
        elif current is not None:
            sections[current].append(line)
    if not _valid_section_order(sections):
        return ParsedCompletion("", format_valid=False, reason_code="missing_or_unordered_sections")
    sections = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    if not all(sections.values()):
        return ParsedCompletion("", format_valid=False, reason_code="empty_section")
    step_count = sum(bool(line.strip()) for line in sections["reasoning"].split("\n"))
    within_limit = max_steps is None or step_count <= max_steps
    return ParsedCompletion(
        content=sections["final"] if within_limit else "", reasoning_content=sections["reasoning"],
        verification_content=sections.get("verification"), plan_content=sections.get("plan"),
        format_valid=within_limit, reason_code=None if within_limit else "step_limit", step_count=step_count,
    )
