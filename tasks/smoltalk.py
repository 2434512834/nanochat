"""
SmolTalk by HuggingFace. Good "general" conversational dataset.
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
We use the "smol" version, which is more appropriate for smaller models.
"""

from tasks.common import Task, load_hub_dataset
from nanochat.chat_protocol import (
    UNSUPPORTED_CHAT_ROLES, UNSUPPORTED_CONVERSATION_FIELDS, UnsupportedChatFieldError,
    validate_chat_fields,
)

class SmolTalk(Task):
    """ smol-smoltalk dataset. train is 460K rows, test is 24K rows. """

    def __init__(self, split, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "SmolTalk split must be train|test"
        self.subset = "default"
        self.split = split
        self.ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        self.length = len(self.ds)

    def num_examples(self):
        return self.length

    def preflight_chat_fields(self):
        # A fixed Arrow text schema only needs a vectorized scan of role values.
        import pyarrow as pa
        import pyarrow.compute as pc

        table = self.ds.table
        nested = table.schema.field("messages").type
        has_extra_fields = any(name in table.column_names for name in UNSUPPORTED_CONVERSATION_FIELDS)
        if not has_extra_fields and (pa.types.is_list(nested) or pa.types.is_large_list(nested)):
            message = nested.value_type
            if (pa.types.is_struct(message) and {field.name for field in message} == {"role", "content"}
                    and pa.types.is_string(message.field("content").type)
                    and pa.types.is_string(message.field("role").type)):
                roles = pc.struct_field(pc.list_flatten(table.column("messages")), "role")
                unsupported = pa.array(sorted(UNSUPPORTED_CHAT_ROLES), type=roles.type)
                if not pc.any(pc.is_in(roles, value_set=unsupported)).as_py():
                    return
        for index in range(len(self.ds)):
            try:
                validate_chat_fields(self.ds[index])
            except UnsupportedChatFieldError as error:
                raise ValueError(f"SmolTalk train logical source index {index}: {error}") from error
            except ValueError:
                continue  # Malformed rows retain the existing data rejection policy.

    def get_example(self, index):
        row = self.ds[index]
        messages = row["messages"]
        try:
            validate_chat_fields(row)
        except UnsupportedChatFieldError:
            raise
        except ValueError:
            pass  # Existing structural checks below handle malformed rows.
        # ---------------------------------------------------------------------
        # sanity checking asserts here
        # TODO: we could remove these asserts later, for now just don't want any footguns
        # there is an optional system message at the beginning
        assert len(messages) >= 1
        first_message = messages[0]
        if first_message["role"] == "system":
            rest_messages = messages[1:] # optional system message is OK
        else:
            rest_messages = messages
        assert len(rest_messages) >= 2, "SmolTalk messages must have at least 2 messages"
        for i, message in enumerate(rest_messages):
            # user and assistant alternate as user,assistant,user,assistant,...
            expected_role = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == expected_role, f"Message {i} has role {message['role']} but should be {expected_role}"
            assert isinstance(message["content"], str), "Content must be a string"
        # ---------------------------------------------------------------------
        # create and return the Conversation object (ok to emit the system message too)
        conversation = {
            "messages": messages,
        }
        return conversation
