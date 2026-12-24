import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pred = Path(tmp.name) / "predictions.jsonl"
        self.gold = HERE / "sample" / "test_gold.jsonl"
        self.rows = [json.loads(s) for s in self.gold.read_text(encoding="utf8").splitlines()]
        self.groups = sorted({r["group_id"] for r in self.rows})

    def write(self, records):
        self.pred.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")

    def test_full_and_empty(self):
        self.write({"id": r["id"], "answer": int(r["answer"]) if r["answer"].isdigit()
                    else " " + r["answer"] + "\n"} for r in reversed(self.rows))
        scores = score(self.gold, self.pred)
        self.assertEqual(scores["overall"]["accuracy"], 1.0)
        self.assertEqual(scores["all_seven"]["accuracy"], 1.0)
        self.write([])
        scores = score(self.gold, self.pred)
        self.assertEqual(scores["overall"]["accuracy"], 0.0)
        self.assertEqual(scores["missing"], 21)

    def test_joint_and_missing(self):
        preds = []
        for r in self.rows:
            i = self.groups.index(r["group_id"])
            if (i, r["task"]) in {(0, "choose_probe"), (1, "after_probe")}:
                continue
            wrong = i == 1 and r["task"] == "retain"
            preds.append({"id": r["id"], "answer": r["answer"] + ("。" if wrong else "")})
        self.write(preds)
        result = score(self.gold, self.pred)
        self.assertEqual(result["missing"], 2)
        self.assertEqual(result["overall"], {"correct": 18, "total": 21, "accuracy": 18/21})
        self.assertEqual(result["by_task"]["retain"]["accuracy"], 2/3)
        self.assertEqual(result["by_task"]["correct"]["accuracy"], 1)
        self.assertEqual(result["probe_joint"]["accuracy"], 1/3)
        self.assertEqual(result["correct_retain_joint"]["accuracy"], 2/3)
        self.assertEqual(result["all_seven"]["accuracy"], 1/3)

    def test_invalid_input(self):
        for records, message in (([self.rows[0]] * 2, "重复 id"),
                                 ([{"id": "unknown", "answer": "1"}], "未知 id"),
                                 ([{"id": "abc", "answer": True}], "answer")):
            self.write(records)
            with self.assertRaisesRegex(ValueError, message):
                score(self.gold, self.pred)
        self.write(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            score(self.pred, self.pred)


if __name__ == "__main__":
    unittest.main()
