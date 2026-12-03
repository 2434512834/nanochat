"""Local JSONL and Parquet multi-domain RL tasks with external verifiers."""

from nanochat.data_quality.multidomain import (
    conversation_for_record,
    load_records_snapshot,
    verify_completion,
)
from tasks.common import Task


class MultiDomainTask(Task):
    def __init__(self, path, **kwargs):
        super().__init__(**kwargs)
        self.path = str(path)
        self.rows, self.data_identity = load_records_snapshot(path)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return conversation_for_record(self.rows[index])

    def _record(self, conversation):
        record = conversation.get("multidomain_record") if isinstance(conversation, dict) else None
        if not isinstance(record, dict):
            raise ValueError("conversation is missing multidomain_record")
        return record

    def evaluate_detail(self, conversation, completion):
        return verify_completion(self._record(conversation), completion)

    def evaluate(self, problem, completion):
        return int(self.evaluate_detail(problem, completion).correct)

    def reward(self, conversation, completion):
        return float(self.evaluate(conversation, completion))
