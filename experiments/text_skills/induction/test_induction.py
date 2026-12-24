import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make as m


def rows(text):
    return [tuple(map(int,t.split("，"))) for t in re.findall(r"（([0-9，]+)）",text)]


class InductionTest(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(set.union(*(set(m.rules(s)) for s in m.SPLITS))),18)
        self.assertEqual(m.generate("train",3),m.generate("train",3))
        for bad in (True, 0, -3, 1.2):
            with self.assertRaises(ValueError):
                m.generate("train",bad)

    def test_nonunique(self):
        a,b = m.rules("train")[:2]
        x,y = (6,6,7,8,9,10),(7,6,8,9,10,11)
        self.assertEqual(m.predict([a,b],[(x,8)],x),"8")
        self.assertEqual(m.predict([a,b],[(x,8)],y),"无法判断")
        self.assertEqual(m.predict([a,b],[(x,8),(y,9)],y),"9")
        self.assertEqual(m.predict([a,b],[(x,7)],y),"记录冲突")

    def test_prompts(self):
        rng = random.Random(88)
        for split in m.SPLITS:
            pool=m.rules(split)
            for i in range(100):
                cases = {r["task"]:r["messages"] for r in m.case(rng,split,i)}
                def gold(k):
                    return cases[k][-1]["content"]
                def observations(k):
                    text=cases[k][0]["content"]
                    return list(zip(rows(text),map(int,re.findall(r"得到 (\d+)。",text))))
                ask=cases["choose_probe"][0]["content"]
                obs=observations("choose_probe")
                left=m.compatible(pool,obs)
                self.assertEqual(len(left),2)
                options=rows(ask)[-2:]
                valid=[k for k,x in zip("甲乙",options) if len({m.value(r,x) for r in left})==2]
                self.assertEqual(valid,[gold("choose_probe")])
                self.assertEqual(gold("ambiguous"),"无法判断")
                self.assertEqual(gold("inconsistent"),"记录冲突")
                self.assertEqual(m.compatible(pool,observations("inconsistent")),[])
                for key in ("ambiguous","consensus"):
                    x=rows(cases[key][0]["content"])[-1]
                    self.assertEqual(gold(key),m.predict(pool,obs,x))
                self.assertTrue(gold("consensus").isdigit())
                for key in ("correct","retain"):
                    facts=observations(key)
                    surviving=m.compatible(pool,facts)
                    self.assertEqual(list(map(m.name,surviving)),[gold(key)])
                    guess=re.search("规则是“(.*?)”",cases[key][0]["content"])[1]
                    self.assertEqual(guess==gold(key), key=="retain")
                self.assertEqual(cases["after_probe"][:2],cases["choose_probe"])
                turn=cases["after_probe"][2]["content"]
                self.assertEqual(facts[-1],(options["甲乙".index(valid[0])],int(re.search(r"为 (\d+)。",turn)[1])))
                self.assertEqual(gold("after_probe"),m.predict(pool,facts,rows(turn)[0]))

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"example"
            m.write(out,9,9)
            def load(stem):
                return [json.loads(s) for s in (out/(stem+".jsonl")).read_text(encoding="utf8").splitlines()]
            test=load("test_prompts")
            self.assertEqual({x["id"] for x in test},{x["id"] for x in load("test_gold")})
            self.assertEqual(len(test),21)
            for x in test:
                self.assertEqual(set(x),{"id","messages"})
                self.assertEqual(x["messages"][-1]["role"],"user")
            for x in load("train")+load("validation"):
                self.assertEqual([t["role"] for t in x["messages"]],["user","assistant"]*(len(x["messages"])//2))
            with self.assertRaises(FileExistsError):
                m.write(out,9,9)


if __name__=="__main__":
    unittest.main()
