"""Random-access stage examples backed by an anonymous temporary file."""
from array import array
from collections.abc import Sequence
import json
from tempfile import TemporaryFile


class DiskExamples(Sequence):
    def __init__(self, resources):
        self.file = resources.enter_context(TemporaryFile(mode="w+b"))
        self.offsets = array("Q")
        self._end = 0

    def extend(self, examples):
        for example in examples:
            record = {"pairs": example, "info": example.info} if hasattr(example, "info") else example
            line = json.dumps(record, separators=(",", ":")).encode("ascii") + b"\n"
            # load_examples calls extend for each source line. Seeking to EOF
            # would flush every buffered write. Check after advancing the
            # iterable because producing an example can itself read this file.
            offset = self.file.tell()
            if offset != self._end:
                offset = self.file.seek(0, 2)
            if self.file.write(line) != len(line):
                raise OSError("Incomplete disk example write")
            self.offsets.append(offset)
            self._end = offset + len(line)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        self.file.seek(self.offsets[index])
        record = json.loads(self.file.readline())
        if isinstance(record, dict):
            from .agent_examples import StageExample
            return StageExample(map(tuple, record["pairs"]), record["info"])
        return tuple(map(tuple, record))

    def retain(self, indices):
        self.offsets = array("Q", (self.offsets[i] for i in indices))

    def sort(self, *, key):
        self.retain(sorted(range(len(self)), key=lambda i: key(self[i])))
