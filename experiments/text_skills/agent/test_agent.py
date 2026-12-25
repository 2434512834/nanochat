import json
import unittest
import tempfile
from pathlib import Path

from requirements_agent import CASES, Env, demonstrations, encode, export, run


def read_pair(env):
    for source in ("A","B"):
        env.step(encode({"op":"read","id":source}))


class TestTextAgent(unittest.TestCase):
    def test_examples(self):
        demos = dict(demonstrations())
        self.assertEqual(set(demos),set(CASES))
        for name,r in demos.items():
            self.assertEqual(r["audit"][-1]["observation"]["reward"],1)
            self.assertTrue(all(a["observation"]["reward"]==0 for a in r["audit"][:-1]))
            self.assertIn("验收条件",r["prd"])
            self.assertEqual(r["rejected"], int(name=="amendment"))

    def test_missing_is_not_exposed_until_question(self):
        env = Env(CASES["missing"])
        self.assertNotIn("4 人",env.prompt)
        read_pair(env)
        self.assertEqual(env.step('{"op":"submit"}')["reward"],0)
        self.assertNotIn("4 人",env.step('{"op":"ask","field":"上限","reason":"冲突"}')["feedback"])
        good='{"op":"ask","field":"上限","reason":"缺失"}'
        self.assertIn("4 人",env.step(good)["feedback"])
        self.assertNotIn("4 人",env.step(good)["feedback"])

    def test_invalid_json_and_budget(self):
        env = Env(CASES["conflict"],budget=3)
        for raw in ('{"op":"ask","op":"read","id":"A"}','[]','{"op":"write","上限":true}'):
            obs = env.step(raw)
            self.assertFalse(obs["reward"])
        self.assertEqual(env.seen,set())
        self.assertTrue(obs["done"])
        self.assertRaises(RuntimeError,env.step,'{"op":"submit"}')
        self.assertRaises(RuntimeError,env.document)

    def test_cannot_pass_by_guessing(self):
        r = dict(demonstrations())["conflict"]
        env = Env(CASES["conflict"])
        for a in r["audit"]:
            if json.loads(a["action"])["op"]!="ask":
                self.assertFalse(env.step(a["action"])["reward"])
        self.assertIsNone(env.req)

    def test_last_step_and_overbudget(self):
        r = dict(demonstrations())["missing"]
        for cutoff in [5,6]:
            it = iter(a["action"] for a in r["audit"])
            result = run(CASES["missing"],lambda msg:next(it),budget=cutoff)
            self.assertEqual(result["passed"],cutoff==6)
            self.assertEqual(result["audit"][-1]["observation"]["remaining"],0)

    def test_edit_is_checked_on_submit(self):
        env = Env(CASES["amendment"])
        read_pair(env)
        action = {"op":"write","角色":"读者","操作":"预约借书","上限":True,"单位":"本","超限":"拒绝整单"}
        self.assertIn("格式",env.step(encode(action))["feedback"])
        action["上限"]=8
        env.step(encode(action))
        env.step(encode({"op":"tests","验收":[[4,"允许提交"],[5,"允许提交"],[6,"拒绝整单"]]}))
        obs=env.step('{"op":"submit"}')
        self.assertFalse(obs["done"])
        self.assertEqual(len(obs["feedback"]),1)
        action["上限"]=5
        env.step(encode(action))
        self.assertTrue(env.step('{"op":"submit"}')["reward"])

    def test_export_and_supervision(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root=Path(folder)/"demo"
            export(root)
            self.assertRaises(FileExistsError,export,root)
            rows=(root/"sft.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows),3)
        for row in rows:
            msgs=json.loads(row)["messages"]
            self.assertEqual(len(msgs)%2,0)
            for i,m in enumerate(msgs):
                self.assertEqual(m["role"],"assistant" if i%2 else "user")
                if i%2:
                    self.assertIn("op",json.loads(m["content"]))
        outputs=[json.loads(m["content"]) for m in msgs if m["role"]=="assistant"]
        self.assertEqual([a["op"] for a in outputs],["read","read","write","tests","submit"])
        self.assertEqual(outputs[-2]["验收"][1],[5,"允许提交"])
        self.assertIn("边界数量或预期结果不符",msgs[-4]["content"])


if __name__=="__main__":
    unittest.main()
