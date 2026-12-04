"""Input adapters shared by BASE and SFT dialogue preparation."""

import re

BELLE_TURN = re.compile(r"^(Human|Assistant):", re.MULTILINE)


def adapt_record(raw, source_format):
    if source_format == "auto":
        return raw
    if source_format == "lccc":
        if not isinstance(raw, list) or any(not isinstance(text, str) for text in raw):
            raise ValueError("LCCC record must be an array of alternating utterance strings")
        return {"messages": [
            {"role": "user" if index % 2 == 0 else "assistant", "content": text}
            for index, text in enumerate(raw)
        ]}

    if not isinstance(raw, dict) or raw.get("input") not in (None, ""):
        raise ValueError("BELLE multi-turn records require an empty input field")
    instruction, output = raw.get("instruction"), raw.get("output")
    if not isinstance(instruction, str) or not isinstance(output, str) or not output.strip():
        raise ValueError("BELLE multi-turn records require instruction and output text")
    instruction = instruction.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(BELLE_TURN.finditer(instruction))
    if not markers or instruction[:markers[0].start()].strip():
        raise ValueError("BELLE instruction must start with a role marker")
    messages = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() - 1 if index + 1 < len(markers) else len(instruction)
        messages.append({
            "role": "user" if marker[1] == "Human" else "assistant",
            "content": instruction[marker.end():end].removeprefix(" "),
        })
    if messages[-1]["role"] == "assistant":
        messages[-1]["content"] += output
    else:
        messages.append({"role": "assistant", "content": output})
    return {"messages": messages}
