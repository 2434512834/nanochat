"""Local LCCC dialogues read from the structured Parquet turns column."""

from bisect import bisect_right

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.dataset import get_parquet_paths
from tasks.common import Task


class LCCC(Task):
    def __init__(self, dataset_path, split, **kwargs):
        super().__init__(**kwargs)
        self._groups = []
        self._group_ends = []
        num_rows = 0
        for path in get_parquet_paths(split, dataset_path):
            with pq.ParquetFile(path) as parquet:
                schema = parquet.schema_arrow
                turns_type = schema.field("turns").type if "turns" in schema.names else None
                if turns_type is None or not pa.types.is_list(turns_type) or not pa.types.is_string(turns_type.value_type):
                    raise ValueError(f"{path} needs a list<string> turns column. Convert LCCC with --preserve-turns.")
                for group_index in range(parquet.num_row_groups):
                    num_rows += parquet.metadata.row_group(group_index).num_rows
                    self._groups.append((path, group_index))
                    self._group_ends.append(num_rows)
        if not num_rows:
            raise ValueError(f"The local LCCC {split} split has no rows: {dataset_path}")

        self._file = None
        self._file_path = None
        self._cached_group = None
        self._cached_turns = None

    def num_examples(self):
        return self._group_ends[-1]

    def get_example(self, index):
        """Return complete prompt/reply pairs, or None for an unusable row."""
        if not 0 <= index < self.num_examples():
            raise IndexError(index)
        group = bisect_right(self._group_ends, index)
        if group != self._cached_group:
            path, group_index = self._groups[group]
            if path != self._file_path:
                if self._file is not None:
                    self._file.close()
                self._file = pq.ParquetFile(path)
                self._file_path = path
            self._cached_turns = self._file.read_row_group(group_index, columns=["turns"]).column("turns")
            self._cached_group = group

        start = self._group_ends[group - 1] if group else 0
        turns = self._cached_turns[index - start].as_py()
        if not turns:
            return None
        complete_turns = turns[:len(turns) - len(turns) % 2]
        if not complete_turns or any(turn is None or not turn.strip() for turn in complete_turns):
            return None
        return {"messages": [
            {"role": "user" if i % 2 == 0 else "assistant", "content": turn}
            for i, turn in enumerate(complete_turns)
        ]}


def render_lccc_conversation(tokenizer, conversation, max_tokens, assistant_end):
    """Keep only complete, supervised replies that fit in the model context."""
    if conversation is None:
        return None
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=max_tokens)
    for end in range(len(ids), 0, -1):
        if ids[end - 1] == assistant_end:
            return ids[:end], mask[:end]
    return None
