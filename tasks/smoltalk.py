"""
SmolTalk by HuggingFace. Good "general" conversational dataset.
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
We use the "smol" version, which is more appropriate for smaller models.
"""

from nanochat.data_quality.article_lineage import record_metadata
from tasks.common import Task, load_hub_dataset


class SmolTalk(Task):
    """smol-smoltalk dataset. train is 460K rows, test is 24K rows."""

    def __init__(self, split, **kwargs):
        super().__init__(**kwargs)
        if split not in {"train", "test"}:
            raise ValueError("SmolTalk split must be train|test")
        self.ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        self.length = len(self.ds)

    def num_examples(self):
        return self.length

    def get_example(self, index):
        row = self.ds[index]
        if not isinstance(row, dict):
            raise TypeError("SmolTalk row must be an object")
        messages = row.get("messages")
        # ---------------------------------------------------------------------
        # Validate the conversation contract before it reaches the SFT loader.
        # there is an optional system message at the beginning
        if not isinstance(messages, list) or not messages:
            raise ValueError("SmolTalk messages must be a non-empty list")
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(f"SmolTalk message {i} must be an object")
            if not isinstance(message.get("content"), str):
                raise TypeError(f"SmolTalk message {i} content must be a string")
        first_message = messages[0]
        rest_messages = messages[1:] if first_message["role"] == "system" else messages
        if len(rest_messages) < 2:
            raise ValueError("SmolTalk messages must have at least 2 messages")
        if len(rest_messages) % 2 != 0:
            raise ValueError("SmolTalk messages must end with an assistant message")
        for i, message in enumerate(rest_messages):
            # user and assistant alternate as user,assistant,user,assistant,...
            expected_role = "user" if i % 2 == 0 else "assistant"
            if message.get("role") != expected_role:
                raise ValueError(
                    f"message {i} has role {message.get('role')!r}, expected {expected_role!r}"
                )
        metadata = record_metadata(row, source=f"SmolTalk row {index}")
        # The Hub source column labels a contributing dataset.
        if "source" in row:
            metadata.setdefault("hub_source", row["source"])
        conversation = {"messages": messages}
        if metadata:
            conversation["metadata"] = metadata
        return conversation
