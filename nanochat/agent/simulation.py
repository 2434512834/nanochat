"""Offline business tools. Only this session's drafts and virtual files are mutable."""
from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
import operator

from nanochat.calculator import use_calculator
from nanochat.rewards import same

from .protocol import ActionError
from .tools import Workspace, page


def _day(text: str) -> date:
    value = date.fromisoformat(text)
    if text != value.isoformat():
        raise ActionError("INVALID_ARGUMENT", "Expected YYYY-MM-DD")
    return value


def _convert(value, unit: str, target: str):
    for units in ({"g": 1, "kg": 1000}, {"cm": 1, "m": 100}):
        if unit in units and target in units:
            return value * units[unit] / units[target]
    raise ActionError("INVALID_ARGUMENT", "Incompatible units")


class Simulation:
    def __init__(self, env: dict, workspace: Workspace):
        self.env = env
        self.workspace = workspace
        self.records = deepcopy(env.get("state", {}))
        self.unconfirmed = set()
        self.plan = []

    def _change(self, tool: str, args: dict):
        key = args["id"]
        if key in self.unconfirmed:
            raise ActionError("CONFLICT", "Check status before another operation")
        if tool == "create_draft":
            if key in self.records:
                raise ActionError("CONFLICT", "Draft already exists")
            record = dict(status="draft", fields=deepcopy(args["fields"]))
        else:
            record = deepcopy(self.records[key])
            if (record["status"] != "draft"
                    and not (tool == "cancel" and record["status"] == "submitted")):
                raise ActionError("CONFLICT", "Invalid state transition")
            if tool == "update_draft":
                record["fields"].update(deepcopy(args["fields"]))
            else:
                record["status"] = "submitted" if tool == "submit" else "cancelled"
        self.records[key] = record
        if tool == "submit" and self.env.get("timeout_after_submit", False):
            self.unconfirmed.add(key)
            raise ActionError("TIMEOUT", "Outcome unknown, check status")
        return deepcopy(record)

    def handle(self, tool: str, args: dict):
        env = self.env
        if tool == "query_inventory":
            product, warehouse = args["product"], args["warehouse"]
            stock = env.get("inventory", {})[warehouse][product]
            if isinstance(stock, dict):
                return deepcopy(stock)
            return dict(product=product, warehouse=warehouse, quantity=stock)
        if tool == "lookup_product":
            item = env.get("products", {})[args["product"]]
            return deepcopy(item) if isinstance(item, dict) else {"id": item}
        if tool == "query_order":
            return deepcopy(env.get("orders", {})[args["order_id"]])
        if tool == "query_table":
            rows = self.workspace.tables[args["table"]]
            matches = [row for row in rows if all(k in row and same(row[k], v)
                       for k, v in args["where"].items())]
            return deepcopy(page(args, matches))
        if tool == "calculate":
            op = {"add": operator.add, "subtract": operator.sub,
                  "multiply": operator.mul, "divide": operator.truediv}[args["op"]]
            return op(args["a"], args["b"])
        if tool == "calculator":
            result = use_calculator(args["expression"])
            if result is None:
                raise ActionError("INVALID_ARGUMENT", "Rejected calculator expression")
            return result
        if tool == "date_shift":
            return (_day(args["date"]) + timedelta(days=args["days"])).isoformat()
        if tool == "convert":
            return _convert(**args)
        if tool == "calendar":
            day = _day(args["date"]).isoformat()
            return deepcopy(env.get("calendar", {}).get(day, []))
        if tool == "knowledge":
            return deepcopy(env.get("knowledge", {})[args["query"]])
        if tool == "get_status":
            return deepcopy(self.records[args["id"]])
        if tool in {"create_draft", "update_draft", "submit", "cancel"}:
            return self._change(tool, args)
        if tool == "plan":
            self.plan = list(args["steps"])
            return self.plan
        return self.workspace.handle(tool, args)
