"""Map MiniMind source records into the common corpus schema."""


def pretrain(row):
    if not isinstance(row, dict) or "text" not in row:
        raise ValueError("MiniMind Pretrain requires a text field")
    return {"text": row["text"]}


def sft(row):
    if not isinstance(row, dict) or "conversations" not in row:
        raise ValueError("MiniMind SFT requires a conversations field")
    original = row["conversations"]
    metadata = {key: value for key, value in row.items() if key != "conversations"}
    if not isinstance(original, list):
        return {"messages": original, "metadata": metadata}
    messages = []
    for item in original:
        if isinstance(item, dict) and "reasoning_content" in item:
            reasoning, answer = item["reasoning_content"], item.get("content")
            if reasoning == "":
                item = {key: value for key, value in item.items() if key != "reasoning_content"}
            elif (item.get("role") == "assistant" and isinstance(reasoning, str) and reasoning.strip()
                  and isinstance(answer, str) and answer.strip() and not item.get("tool_calls")):
                item = {key: value for key, value in item.items() if key != "reasoning_content"}
                item["content"] = [{"type": "reasoning", "text": reasoning}, {"type": "final", "text": answer}]
        messages.append(item)
    if messages != original:
        metadata = {"source_fields": metadata, "source_conversations": original}
    return {"messages": messages, "metadata": metadata}
