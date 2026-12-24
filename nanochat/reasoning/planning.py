"""Check public task dependencies without supplying a solution to the decoder."""
from dataclasses import dataclass
from graphlib import TopologicalSorter
import json

from nanochat.training_routes.admission import parse_training_row


@dataclass(frozen=True)
class Plan:
    tasks: tuple[str, ...]
    before: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if (not self.tasks or not all(isinstance(t, str) and t.strip() == t and t for t in self.tasks)
                or len(set(self.tasks)) != len(self.tasks)):
            raise ValueError("Expected distinct task names")
        graph = TopologicalSorter()
        for first, second in self.before:
            if first not in self.tasks or second not in self.tasks:
                raise ValueError("Unknown dependency")
            graph.add(second, first)
        graph.prepare()  # Reject impossible public specifications before decoding.

    def prompt(self):
        data = json.dumps({"任务": self.tasks, "先后约束": self.before}, ensure_ascii=False)
        return ("请规划以下任务，每项执行一次。每个约束中前项必须早于后项。"
                '只输出 JSON 对象，唯一字段“顺序”的值为任务名称数组。\n' + data)

    def check(self, text):
        try:
            obj = parse_training_row(text)
        except (ValueError, RecursionError):
            return "输出必须是一个合法的 JSON 对象，不能有重复键或附加说明。"
        if set(obj) != {"顺序"} or not isinstance(obj["顺序"], list):
            return "只能用“顺序”字段，值必须是数组。"
        positions = {}
        for i, item in enumerate(obj["顺序"], 1):
            if not isinstance(item, str) or item not in self.tasks:
                return f"第{i}项不是原任务名称。"
            if item in positions:
                return f"第{i}项与第{positions[item]}项重复。"
            positions[item] = i
        if len(positions) != len(self.tasks):
            return f"遗漏了{len(self.tasks)-len(positions)}项任务。"
        for i, (first, second) in enumerate(self.before, 1):
            if positions[first] >= positions[second]:
                return f"第{i}条先后约束未满足，请核对第{positions[first]}和第{positions[second]}项。"
        return None
