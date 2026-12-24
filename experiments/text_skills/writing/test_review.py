import unittest, tempfile, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import review

class TestReview(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(review.validate()[0]),8)

    def test_recover_order_and_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dev,_=review.validate()
            candidates=[root/"a",root/"b"]
            for k,path in enumerate(candidates):
                review.write(path,[{"id":i,"answer":"fixture"+str(k)} for i in dev])
            review.create(candidates,123,root/"review")
            key=root/"review"/"private.jsonl"
            raw=root/"review"/"review.jsonl"
            cases=review.read(raw)
            with self.assertRaises(ValueError):
                review.score(raw,key)
            for n,row in enumerate(cases):
                for side in "AB":
                    entry=row[side]
                    entry["pass"]=n>0 and entry["answer"]=="fixture1"
                    entry["scores"]={k:1 if entry["pass"] else 2 for k in review.DIMS}
                    entry["evidence"]="fixture"
            review.write(root/"filled",cases)
            out=review.score(root/"filled",key)
            self.assertEqual(out["outcomes"],{"first":0,"second":7,"both_fail":1,"tie":0})
            cases[-1]["A"]["answer"]="tampered"
            review.write(root/"bad",cases)
            with self.assertRaises(ValueError):
                review.score(root/"bad",key)
if __name__=="__main__":
    unittest.main()
