"""Local LCCC dialogues read from the structured Parquet turns column."""

from bisect import bisect_right
from collections import OrderedDict
from threading import Lock

import pyarrow as pa
import pyarrow.parquet as pq

from data.document_identity import LINEAGE_COLUMNS
from data.text_signals import has_visible_text
from nanochat.dataset import get_parquet_paths
from nanochat.training_routes.admission import parse_training_row
from nanochat.tokenizer import render_complete_assistant_prefix
from tasks.common import Task

ROW_GROUP_CACHE_BYTES = 64 * 1024 * 1024
MESSAGES_COLUMN = "messages_json"


def parquet_dialogue(row):
    if MESSAGES_COLUMN in row:
        conversation = parse_training_row(row[MESSAGES_COLUMN])
        messages = conversation["messages"]
        return {"status": "accepted", "reason_code": "complete", "messages": messages,
                "original_turns": len(messages), "retained_turns": len(messages), "task": conversation["task"]}
    return classify_lccc_turns(row["turns"])


class LCCC(Task):
    def __init__(self, dataset_path, split, *, include_identity=False, **kwargs):
        super().__init__(**kwargs)
        self._identity_fields = (tuple(field for field in (*LINEAGE_COLUMNS, "dataset_revision", "identity_basis")
                                       if field != "sample_id") if include_identity else ())
        self._groups = []
        self._group_columns = []
        self._group_ends = []
        self.structured = False
        num_rows = 0
        for path in get_parquet_paths(split, dataset_path):
            with pq.ParquetFile(path) as parquet:
                schema = parquet.schema_arrow
                turns_type = schema.field("turns").type if "turns" in schema.names else None
                structured = (MESSAGES_COLUMN in schema.names
                              and pa.types.is_string(schema.field(MESSAGES_COLUMN).type))
                if not structured and (turns_type is None or not pa.types.is_list(turns_type)
                                       or not pa.types.is_string(turns_type.value_type)):
                    raise ValueError(f"{path} needs a list<string> turns or structured chat column. "
                                     "Convert LCCC with --preserve-turns.")
                if self._groups and structured != self.structured:
                    raise ValueError("Cannot mix structured and LCCC dialogue shards within one split")
                self.structured = structured
                for group_index in range(parquet.num_row_groups):
                    num_rows += parquet.metadata.row_group(group_index).num_rows
                    columns = [name for name in (MESSAGES_COLUMN if structured else "turns",
                                                 "sample_id", "source_file", "source_position",
                                                 "expected_behavior", *self._identity_fields)
                               if name in schema.names]
                    self._groups.append((path, group_index))
                    self._group_columns.append(columns)
                    self._group_ends.append(num_rows)
        if not num_rows:
            raise ValueError(f"The local LCCC {split} split has no rows: {dataset_path}")

        self._file = None
        self._file_path = None
        self._row_group_cache = OrderedDict()
        self._cached_bytes = 0
        self._row_group_lock = Lock()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_row_group_lock")
        state.update(_file=None, _file_path=None, _row_group_cache=OrderedDict(), _cached_bytes=0)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._row_group_lock = Lock()

    def num_examples(self):
        return self._group_ends[-1]

    def get_example(self, index):
        """Return complete prompt/reply pairs, or None for an unusable row."""
        decision = self.get_example_decision(index)
        if decision["status"] != "accepted":
            return None
        result = {"messages": decision["messages"]}
        if "task" in decision:
            result["task"] = decision["task"]
        if self._identity_fields:
            result.update(decision["source_identity"])
        if "expected_behavior" in decision:
            result["expected_behavior"] = decision["expected_behavior"]
        return result

    def get_example_decision(self, index):
        """Return a traceable accept/trim/reject decision for one raw dialogue."""
        if not 0 <= index < self.num_examples():
            raise IndexError(index)
        group = bisect_right(self._group_ends, index)
        with self._row_group_lock:
            table = self._read_row_group(group)
        start = self._group_ends[group - 1] if group else 0
        local_row = index - start
        row = table.slice(local_row, 1).to_pylist()[0]
        return self._describe_row(row, group, local_row)

    def _read_row_group(self, group):
        path, group_index = self._groups[group]
        table = self._row_group_cache.get(group)
        if table is None:
            columns = self._group_columns[group]
            if path != self._file_path:
                if self._file is not None:
                    self._file.close()
                self._file = pq.ParquetFile(path)
                self._file_path = path
            table = self._file.read_row_group(group_index, columns=columns)
            if table.nbytes <= ROW_GROUP_CACHE_BYTES:
                while self._cached_bytes + table.nbytes > ROW_GROUP_CACHE_BYTES:
                    _, evicted = self._row_group_cache.popitem(last=False)
                    self._cached_bytes -= evicted.nbytes
                self._row_group_cache[group] = table
                self._cached_bytes += table.nbytes
        else:
            self._row_group_cache.move_to_end(group)
        return table

    def _describe_row(self, row, group, local_row):
        path, group_index = self._groups[group]
        decision = parquet_dialogue(row)
        if self._identity_fields:
            decision["source_identity"] = {field: row[field] for field in (
                *self._identity_fields, "sample_id", "source_file", "source_position",
            )
                                           if row.get(field) is not None}
        if row.get("expected_behavior") in ("answer", "clarify", "refuse"):
            decision["expected_behavior"] = row["expected_behavior"]
        decision.update(
            sample_id=row.get("sample_id") or f"{path}:{group_index}:{local_row}",
            source_file=row.get("source_file") or str(path),
            source_position=(row.get("source_position") if row.get("source_position") is not None
                             else {"row_group": group_index, "row": local_row}),
        )
        return decision


def classify_lccc_turns(turns):
    """Keep complete User/Assistant pairs; never supervise an unfinished reply."""
    if not isinstance(turns, list) or not turns:
        return {"status": "rejected", "reason_code": "empty_dialogue", "original_turns": 0,
                "retained_turns": 0, "messages": []}
    original = len(turns)
    kept = original - original % 2
    if kept == 0:
        return {"status": "rejected", "reason_code": "no_complete_pair", "original_turns": original,
                "retained_turns": 0, "messages": []}
    if any(not isinstance(turn, str) for turn in turns[:kept]):
        return {"status": "rejected", "reason_code": "invalid_turn_type", "original_turns": original,
                "retained_turns": 0, "messages": []}
    if any(not has_visible_text(turn) for turn in turns[:kept]):
        return {"status": "rejected", "reason_code": "empty_message", "original_turns": original,
                "retained_turns": 0, "messages": []}
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": turn}
        for i, turn in enumerate(turns[:kept])
    ]
    return {"status": "accepted", "reason_code": "trimmed_unanswered_user" if kept < original else "complete",
            "original_turns": original, "retained_turns": kept, "messages": messages}


def render_lccc_conversation(tokenizer, conversation, max_tokens, assistant_end):
    """Keep only complete, supervised replies that fit in the model context."""
    if conversation is None:
        return None
    rendered = render_complete_assistant_prefix(tokenizer, conversation, max_tokens, assistant_end)
    return rendered[:2] if rendered is not None else None
